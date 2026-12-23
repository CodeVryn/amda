//! Native AMDGPU Matrix-Core (`v_mfma_i32_16x16x32_i8` / `v_wmma_i32_16x16x16_iu8`) Quantized
//! Prefill `MMQ` (`mul_mat_q`) LLVM IR emitter and `llama.cpp` ABI interceptor.
//!
//! Emits a single multi-entry `amdgcn-amd-amdhsa` HSACO module containing 84 matrix-core MMQ
//! kernels across all 7 supported quantized formats (`Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, `Q5_K`,
//! `Q6_K`, `IQ4_XS`) and 12 tile geometries (`t64x32`, `t64x32_sb`, `t64x64`, `t64x64_sb`,
//! `t128x64`, `t128x64_sb`, `glu_t64x64`, `id_t64x32`, `id_t64x32_sb`, `id_t64x64`,
//! `id_glu_t64x32`, `id_glu_t64x32_sb`).

use crate::error::CompileError;
use crate::ggml_fingerprint::ParsedGgmlMmqFewSymbol;
use crate::q4_gemv::GgmlMmQuantType;
use amda_elf::{IsaTarget, KernelArgMetadata, KernelMetadata, ValueKind};
use std::fmt::Write as _;

/// Sentinel string passed to `cuModuleLoadData` to request the native matrix-core MMQ module.
pub const MMQ_MODULE_SENTINEL: &str = "; AMDA_MMQ_MODULE";
/// Versioned AOT / artifact-cache key tag for the multi-kernel matrix-core MMQ module.
pub const MMQ_AOT_TAG: &[u8] = b"; AMDA_MMQ_MODULE v14";
/// Previous embedded AOT tag (`v13`, 84 kernels) retained as fallback when external LLVM is unavailable.
pub const MMQ_PREV_AOT_TAG: &[u8] = b"; AMDA_MMQ_MODULE v13";
/// Workgroup thread count shared across all native `amda_ggml_mmq_*` kernels (`256` threads).
pub const GGML_MMQ_THREADS: u32 = 256;
/// Kernarg segment byte size for `amda_ggml_mmq_*` (`6` pointers + `20` scalars = `128` B).
pub const GGML_MMQ_KERNARG_BYTES: u32 = 128;
/// Number of kernels exported by legacy `v8` AOT bundles (`7` tile variants × `7` quant types).
pub const MMQ_LEGACY_KERNEL_COUNT: usize = 49;
/// Number of kernels exported by `v9` AOT bundles (`8` tile variants × `7` quant types).
pub const MMQ_V9_KERNEL_COUNT: usize = 56;
/// Number of kernels exported by `v10` AOT bundles (`9` tile variants × `7` quant types).
pub const MMQ_V10_KERNEL_COUNT: usize = 63;
/// Number of kernels exported by `v11` AOT bundles (`10` tile variants × `7` quant types).
pub const MMQ_V11_KERNEL_COUNT: usize = 70;
/// Number of kernels exported by `v13` AOT bundles (`12` tile variants × `7` quant types).
pub const MMQ_V13_KERNEL_COUNT: usize = 84;
/// Number of kernels exported by [`emit_mmq_module_llvm_ir`] (`14` tile variants × `7` quant types).
pub const MMQ_KERNEL_COUNT: usize = 98;

const LDS_ROW_STRIDE_I32: u32 = 36;

const MMQ_DATALAYOUT: &str = concat!(
    "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128-",
    "i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-",
    "n32:64-S32-A5-G1-ni:7:8"
);

/// Returns `true` when `target` supports hardware INT8 Matrix-Core (`MFMA` / `WMMA`) MMQ tiles.
pub const fn mmq_matrix_supported(target: IsaTarget) -> bool {
    matches!(
        target,
        IsaTarget::Gfx942
            | IsaTarget::Gfx950
            | IsaTarget::Gfx1100
            | IsaTarget::Gfx1101
            | IsaTarget::Gfx1102
            | IsaTarget::Gfx1103
            | IsaTarget::Gfx1150
            | IsaTarget::Gfx1151
            | IsaTarget::Gfx1200
            | IsaTarget::Gfx1201
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MmqArch {
    CdnaMfma,
    Gfx11Wmma,
    Gfx12Wmma,
}

impl MmqArch {
    const fn from_target(target: IsaTarget) -> Option<Self> {
        match target {
            IsaTarget::Gfx942 | IsaTarget::Gfx950 => Some(Self::CdnaMfma),
            IsaTarget::Gfx1100
            | IsaTarget::Gfx1101
            | IsaTarget::Gfx1102
            | IsaTarget::Gfx1103
            | IsaTarget::Gfx1150
            | IsaTarget::Gfx1151 => Some(Self::Gfx11Wmma),
            IsaTarget::Gfx1200 | IsaTarget::Gfx1201 => Some(Self::Gfx12Wmma),
            _ => None,
        }
    }

    const fn wave_size(self) -> u32 {
        match self {
            Self::CdnaMfma => 64,
            Self::Gfx11Wmma | Self::Gfx12Wmma => 32,
        }
    }
}

/// Tile specialization emitted into [`MMQ_MODULE_SENTINEL`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MmqTileVariant {
    /// `64×32×128` unfused tile (`256` threads) for high CU occupancy on `pp128` and narrow K/V.
    T64x32,
    /// Single-buffered `64×32×128` unfused tile (`15,360 B` LDS on `Q8_0`/`Q4_0`/`IQ4_XS`, 3–4 WGs/CU on CDNA3).
    T64x32Sb,
    /// `64×64×128` unfused tile (`256` threads) with doubled `Y` reuse & zero spills on CDNA `pp512+`.
    T64x64,
    /// Single-buffered `64×64×128` unfused tile (`20,480 B` LDS on `Q8_0`/`Q4_0`/`IQ4_XS`, 2–3 WGs/CU on CDNA3).
    T64x64Sb,
    /// `128×64×128` unfused tile (`256` threads) for high arithmetic intensity on RDNA `pp512+`.
    T128x64,
    /// Single-buffered `128×64×128` unfused tile (`2` WGs/CU on CDNA3 when LDS `<= 32 KiB`).
    T128x64Sb,
    /// `64×64×128` fused `Up + Gate + GLU` tile sharing one `Y` (`block_q8_1_mmq`) HBM load.
    GluT64x64,
    /// `64×32×128` MoE-indexed tile (`ids_dst` + `tile_spec`) for grouped expert GEMM (`J <= 32`).
    IdT64x32,
    /// Single-buffered `64×32×128` MoE-indexed tile (`15,488 B` LDS on `Q8_0`/`Q4_0`/`IQ4_XS`).
    IdT64x32Sb,
    /// `64×64×128` MoE-indexed tile (`ids_dst` + `tile_spec`) for grouped expert GEMM (`J > 32`).
    IdT64x64,
    /// `64×32×128` MoE-indexed fused `Up + Gate + GLU` tile (`ids_dst` + `tile_spec`).
    IdGluT64x32,
    /// Single-buffered `64×32×128` MoE-indexed fused `Up + Gate + GLU` tile (`2` WGs/CU on CDNA3).
    IdGluT64x32Sb,
    /// Single-buffered `64×32×128` dense `mul_mat_q_few` tile (`mmq_few_y_frag`, `F32`/`BF16` dst).
    FewT64x32Sb,
    /// Single-buffered `64×32×128` MoE `mul_mat_q_few` tile (`pairs` `[expert, j_sup, e0..e7]`).
    FewIdT64x32Sb,
}

impl MmqTileVariant {
    /// All tile variants emitted per quantization format (`14 * 7 = 98` kernels total).
    pub const ALL: [Self; 14] = [
        Self::T64x32,
        Self::T64x32Sb,
        Self::T64x64,
        Self::T64x64Sb,
        Self::T128x64,
        Self::T128x64Sb,
        Self::GluT64x64,
        Self::IdT64x32,
        Self::IdT64x32Sb,
        Self::IdT64x64,
        Self::IdGluT64x32,
        Self::IdGluT64x32Sb,
        Self::FewT64x32Sb,
        Self::FewIdT64x32Sb,
    ];

    /// Short symbol suffix used in exported kernel names.
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::T64x32 => "t64x32",
            Self::T64x32Sb => "t64x32_sb",
            Self::T64x64 => "t64x64",
            Self::T64x64Sb => "t64x64_sb",
            Self::T128x64 => "t128x64",
            Self::T128x64Sb => "t128x64_sb",
            Self::GluT64x64 => "glu_t64x64",
            Self::IdT64x32 => "id_t64x32",
            Self::IdT64x32Sb => "id_t64x32_sb",
            Self::IdT64x64 => "id_t64x64",
            Self::IdGluT64x32 => "id_glu_t64x32",
            Self::IdGluT64x32Sb => "id_glu_t64x32_sb",
            Self::FewT64x32Sb => "few_t64x32_sb",
            Self::FewIdT64x32Sb => "few_id_t64x32_sb",
        }
    }

    /// Output row tile height `BM`.
    pub const fn bm(self) -> u32 {
        match self {
            Self::T64x32
            | Self::T64x32Sb
            | Self::T64x64
            | Self::T64x64Sb
            | Self::GluT64x64
            | Self::IdT64x32
            | Self::IdT64x32Sb
            | Self::IdT64x64
            | Self::IdGluT64x32
            | Self::IdGluT64x32Sb
            | Self::FewT64x32Sb
            | Self::FewIdT64x32Sb => 64,
            Self::T128x64 | Self::T128x64Sb => 128,
        }
    }

    /// Output column tile width `BN`.
    pub const fn bn(self) -> u32 {
        match self {
            Self::T64x32
            | Self::T64x32Sb
            | Self::IdT64x32
            | Self::IdT64x32Sb
            | Self::IdGluT64x32
            | Self::IdGluT64x32Sb
            | Self::FewT64x32Sb
            | Self::FewIdT64x32Sb => 32,
            Self::T64x64
            | Self::T64x64Sb
            | Self::T128x64
            | Self::T128x64Sb
            | Self::GluT64x64
            | Self::IdT64x64 => 64,
        }
    }

    /// Whether this variant fuses `x` (`up`) + `x_gate` (`gate`) + `glu_op`.
    pub const fn has_glu(self) -> bool {
        matches!(
            self,
            Self::GluT64x64 | Self::IdGluT64x32 | Self::IdGluT64x32Sb
        )
    }

    /// Whether this variant routes columns via MoE (`ids_dst` + `tile_spec`, or `pairs`).
    pub const fn is_moe(self) -> bool {
        matches!(
            self,
            Self::IdT64x32
                | Self::IdT64x32Sb
                | Self::IdT64x64
                | Self::IdGluT64x32
                | Self::IdGluT64x32Sb
                | Self::FewIdT64x32Sb
        )
    }

    /// Whether this variant reads `mmq_few_y_frag` (`mul_mat_q_few`) layout from `y_ptr`.
    pub const fn is_few(self) -> bool {
        matches!(self, Self::FewT64x32Sb | Self::FewIdT64x32Sb)
    }

    const fn sub_mn(self, arch: MmqArch) -> (u32, u32) {
        match (self, arch) {
            (
                Self::T64x32
                | Self::T64x32Sb
                | Self::IdT64x32
                | Self::IdT64x32Sb
                | Self::IdGluT64x32
                | Self::IdGluT64x32Sb
                | Self::FewT64x32Sb
                | Self::FewIdT64x32Sb,
                MmqArch::CdnaMfma,
            ) => (2, 1),
            (
                Self::T64x32
                | Self::T64x32Sb
                | Self::IdT64x32
                | Self::IdT64x32Sb
                | Self::IdGluT64x32
                | Self::IdGluT64x32Sb
                | Self::FewT64x32Sb
                | Self::FewIdT64x32Sb,
                MmqArch::Gfx11Wmma | MmqArch::Gfx12Wmma,
            ) => (1, 1),
            (
                Self::T64x64 | Self::T64x64Sb | Self::GluT64x64 | Self::IdT64x64,
                MmqArch::CdnaMfma,
            ) => (2, 2),
            (
                Self::T64x64 | Self::T64x64Sb | Self::GluT64x64 | Self::IdT64x64,
                MmqArch::Gfx11Wmma | MmqArch::Gfx12Wmma,
            ) => (1, 2),
            (Self::T128x64 | Self::T128x64Sb, MmqArch::CdnaMfma) => (4, 2),
            (Self::T128x64 | Self::T128x64Sb, MmqArch::Gfx11Wmma | MmqArch::Gfx12Wmma) => (2, 2),
        }
    }

    const fn da_slices(qtype: GgmlMmQuantType) -> u32 {
        if matches!(qtype, GgmlMmQuantType::Q6K) {
            8
        } else {
            4
        }
    }

    const fn has_x_min(qtype: GgmlMmQuantType) -> bool {
        matches!(qtype, GgmlMmQuantType::Q4_1 | GgmlMmQuantType::Q4K | GgmlMmQuantType::Q5K)
    }

    const fn y_has_half2_ds4(self, qtype: GgmlMmQuantType) -> bool {
        if self.is_few() {
            // `mmq-few.cu:54`: `mmq_few_ds_layout` uses `DS4` (`half2(d, sum)`) only for `Q4_K`/`Q5_K`
            // (keep `Q4_1` paired with `y_uses_ds4` so all `MMQ_ALL` modules emit valid SSA).
            matches!(
                qtype,
                GgmlMmQuantType::Q4_1 | GgmlMmQuantType::Q4K | GgmlMmQuantType::Q5K
            )
        } else {
            matches!(
                qtype,
                GgmlMmQuantType::Q4_0
                    | GgmlMmQuantType::Q4_1
                    | GgmlMmQuantType::Q4K
                    | GgmlMmQuantType::Q5K
            )
        }
    }

    const fn y_uses_ds4(qtype: GgmlMmQuantType) -> bool {
        matches!(qtype, GgmlMmQuantType::Q4_1 | GgmlMmQuantType::Q4K | GgmlMmQuantType::Q5K)
    }

    /// Static LDS byte footprint needed for one buffer stage of `(variant, qtype)`.
    pub const fn lds_bytes(self, qtype: GgmlMmQuantType) -> u32 {
        let bm = self.bm();
        let bn = self.bn();
        let copies = if self.has_glu() { 2 } else { 1 };
        let lds_a = bm * LDS_ROW_STRIDE_I32 * 4 * copies;
        let lds_b = bn * LDS_ROW_STRIDE_I32 * 4;
        let lds_da = Self::da_slices(qtype) * bm * 4 * copies;
        let lds_ma = if Self::has_x_min(qtype) {
            4 * bm * 4 * copies
        } else {
            0
        };
        let lds_db = 4 * bn * 4;
        let lds_sb = if Self::y_uses_ds4(qtype) {
            4 * bn * 4
        } else {
            0
        };
        lds_a + lds_b + lds_da + lds_ma + lds_db + lds_sb
    }

    const fn ids_lds_bytes(self) -> u32 {
        if self.is_moe() {
            self.bn() * 4
        } else {
            0
        }
    }

    const fn uses_double_buffer(self, arch: MmqArch, qtype: GgmlMmQuantType) -> bool {
        matches!(arch, MmqArch::CdnaMfma)
            && !matches!(
                self,
                Self::T64x32Sb
                    | Self::T64x64Sb
                    | Self::IdT64x32Sb
                    | Self::IdGluT64x32Sb
                    | Self::T128x64Sb
                    | Self::FewT64x32Sb
                    | Self::FewIdT64x32Sb
            )
            && !((self.has_glu() || matches!(self, Self::T128x64))
                && matches!(qtype, GgmlMmQuantType::Q6K))
            && self.lds_bytes(qtype) * 2 + self.ids_lds_bytes() <= 65536
    }

    const fn total_lds_bytes(self, arch: MmqArch, qtype: GgmlMmQuantType) -> u32 {
        let core = if self.uses_double_buffer(arch, qtype) {
            self.lds_bytes(qtype) * 2
        } else {
            self.lds_bytes(qtype)
        };
        core + self.ids_lds_bytes()
    }
}

/// Returns the exported AMDGPU kernel name for `(variant, qtype)`.
pub fn ggml_mmq_kernel_name(variant: MmqTileVariant, qtype: GgmlMmQuantType) -> String {
    format!("amda_ggml_mmq_{}_{}", variant.suffix(), qtype.suffix())
}

/// Parsed upstream `llama.cpp` `mul_mat_q` template symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedGgmlMmqSymbol {
    /// Weight quantization format.
    pub qtype: GgmlMmQuantType,
    /// Upstream `J` tile width parameter.
    pub upstream_j: u32,
    /// Whether `has_fusion` template bool was set.
    pub has_fusion: bool,
}

/// Decoded native AMDA MMQ launch parameters extracted from an intercepted `mul_mat_q` call.
#[derive(Debug, Clone)]
pub struct DecodedGgmlMmqLaunch {
    /// Selected native AMDA tile variant.
    pub variant: MmqTileVariant,
    /// Weight quantization format.
    pub qtype: GgmlMmQuantType,
    /// Matrix-core dispatch grid `[grid_x, grid_y, grid_z]`.
    pub grid_dim: [u32; 3],
    /// Matrix-core workgroup block (`[256, 1, 1]`).
    pub block_dim: [u32; 3],
    /// Destination pointer (`dst`), used to correlate and elide `mul_mat_q_stream_k_fixup`.
    pub dst_ptr: u64,
    /// Stream-K fixup staging buffer (`tmp_fixup`); when non-zero, paired `fixup` launch is elided.
    pub tmp_fixup_ptr: u64,
    /// Weight pointer (`x`).
    pub x_ptr: u64,
    /// Gate weight pointer (`x_gate`).
    pub x_gate_ptr: u64,
    /// Packed activation pointer (`y`, `block_q8_1_mmq` layout).
    pub y_ptr: u64,
    /// Contraction dimension `K` in elements (`blocks_per_ne00 * qk`).
    pub ncols_x: u32,
    /// Row count of `x` (and output rows; `x_gate` also has `nrows_x` rows when fused).
    pub nrows_x: u32,
    /// Output columns (`ncols_dst`).
    pub ncols_dst: u32,
    /// Row stride of `x` in quantized weight blocks.
    pub stride_row_x: u32,
    /// Column stride of `dst` in `f32` elements.
    pub stride_col_dst: u32,
    /// Total output `dst` elements across channels/samples (`ncols_dst * stride_col_dst * z * w`).
    pub nchannels_y: u32,
    /// Sample count (`nsamples_y`).
    pub nsamples_y: u32,
    /// Sample/channel strides for conservative graph aliasing.
    pub stride_sample_y: u32,
    pub stride_channel_y: u32,
    pub ncols_y: u32,
    /// Split-K Z-grid factor (`1` = standard single-pass store; `> 1` = pre-zero + atomic fadd).
    pub split_k: u32,
    /// Number of `f32` elements to zero in `dst` before launching Split-K (`split_k > 1`).
    pub dst_clear_words: usize,
    /// `true` when MoE routing (`ids_dst != 0 && tile_spec != 0` or `pairs != 0`) is active.
    pub is_moe: bool,
    /// `true` when `mul_mat_q_few` outputs `GGML_TYPE_BF16 (30)` rather than `GGML_TYPE_F32 (0)`.
    pub is_bf16_dst: bool,
    /// Packed `128`-byte native kernarg buffer for [`ggml_mmq_kernel_name`].
    pub kernarg: [u8; GGML_MMQ_KERNARG_BYTES as usize],
}

/// Verifies whether `(name, meta)` is an interceptable upstream `llama.cpp` `mul_mat_q` kernel
/// with a `30`-parameter `mmq.cuh` ABI (tolerating extended trailing template parameters).
pub fn parse_ggml_mmq_symbol(name: &str, meta: &KernelMetadata) -> Option<ParsedGgmlMmqSymbol> {
    crate::ggml_fingerprint::fingerprint_ggml_mmq(name, meta, None)
}

/// Structural + Itanium fingerprinter for `mul_mat_q` accepting an optional [`crate::IrKernel`].
pub fn parse_ggml_mmq_structural(
    name: &str,
    meta: &KernelMetadata,
    ir: Option<&crate::IrKernel>,
) -> Option<ParsedGgmlMmqSymbol> {
    crate::ggml_fingerprint::fingerprint_ggml_mmq(name, meta, ir)
}

/// Returns `true` if `(name, meta)` is upstream `llama.cpp` `mul_mat_q_stream_k_fixup` (`14` args).
pub fn is_ggml_mmq_fixup_symbol(name: &str, meta: &KernelMetadata) -> bool {
    name.starts_with("_Z24mul_mat_q_stream_k_fixupI")
        && meta.args.len() == 14
        && meta.args[2].size == 8
        && meta.args[3].size == 8
}

/// Extracts `(dst_ptr, tmp_fixup_ptr)` from an upstream `mul_mat_q_stream_k_fixup` kernarg blob.
pub fn decode_ggml_mmq_fixup_ptrs(meta: &KernelMetadata, ptx_kernargs: &[u8]) -> Option<(u64, u64)> {
    if meta.args.len() < 4 {
        return None;
    }
    let dst = read_le_u64(ptx_kernargs, meta.args[2].offset as usize)?;
    let tmp = read_le_u64(ptx_kernargs, meta.args[3].offset as usize)?;
    Some((dst, tmp))
}

fn read_le_u32(buf: &[u8], off: usize) -> Option<u32> {
    let bytes: [u8; 4] = buf.get(off..off + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

fn read_le_u64(buf: &[u8], off: usize) -> Option<u64> {
    let bytes: [u8; 8] = buf.get(off..off + 8)?.try_into().ok()?;
    Some(u64::from_le_bytes(bytes))
}

/// Decodes and validates an upstream `mul_mat_q` launch into a native matrix-core MMQ dispatch.
pub fn decode_ggml_mmq_launch(
    parsed: ParsedGgmlMmqSymbol,
    meta: &KernelMetadata,
    ptx_kernargs: &[u8],
) -> Option<DecodedGgmlMmqLaunch> {
    decode_ggml_mmq_launch_for_target(parsed, meta, ptx_kernargs, 0, false)
}

/// Target-aware decoder enabling CDNA Split-K and tile sizing based on GPU CU count.
pub fn decode_ggml_mmq_launch_for_target(
    parsed: ParsedGgmlMmqSymbol,
    meta: &KernelMetadata,
    ptx_kernargs: &[u8],
    cu_count: u32,
    is_cdna: bool,
) -> Option<DecodedGgmlMmqLaunch> {
    let a = &meta.args;
    if !(a.len() == 30 || (a.len() == 31 && a[30].size == 4))
        || !GgmlMmQuantType::MMQ_ALL.contains(&parsed.qtype)
    {
        return None;
    }
    if a.len() == 31 {
        let type_dst = read_le_u32(ptx_kernargs, a[30].offset as usize)?;
        if type_dst != 0 {
            return None;
        }
    }
    let x_ptr = read_le_u64(ptx_kernargs, a[0].offset as usize)?;
    let x_gate_ptr = read_le_u64(ptx_kernargs, a[1].offset as usize)?;
    let y_ptr = read_le_u64(ptx_kernargs, a[2].offset as usize)?;
    let ids_dst_ptr = read_le_u64(ptx_kernargs, a[3].offset as usize)?;
    let tile_spec_ptr = read_le_u64(ptx_kernargs, a[4].offset as usize)?;
    let dst_ptr = read_le_u64(ptx_kernargs, a[5].offset as usize)?;
    let tmp_fixup_ptr = read_le_u64(ptx_kernargs, a[6].offset as usize)?;
    let y_scale_ptr = read_le_u64(ptx_kernargs, a[7].offset as usize)?;
    let glu_op = read_le_u32(ptx_kernargs, a[8].offset as usize)?;
    let glu_limit = f32::from_bits(read_le_u32(ptx_kernargs, a[9].offset as usize)?);
    let x_scale_ptr = read_le_u64(ptx_kernargs, a[10].offset as usize)?;
    let gate_scale_ptr = read_le_u64(ptx_kernargs, a[11].offset as usize)?;

    let is_moe = ids_dst_ptr != 0 || tile_spec_ptr != 0;
    if x_ptr == 0
        || y_ptr == 0
        || dst_ptr == 0
        || (ids_dst_ptr != 0) != (tile_spec_ptr != 0)
        || y_scale_ptr != 0
        || x_scale_ptr != 0
        || gate_scale_ptr != 0
        || (parsed.has_fusion && x_gate_ptr == 0)
    {
        return None;
    }

    let k_blocks_x = read_le_u32(ptx_kernargs, a[12].offset as usize + 8)?;
    let nrows_x = read_le_u32(ptx_kernargs, a[13].offset as usize)?;
    let ncols_dst = read_le_u32(ptx_kernargs, a[14].offset as usize)?;
    let stride_row_x = read_le_u32(ptx_kernargs, a[15].offset as usize)?;
    let ncols_y = read_le_u32(ptx_kernargs, a[16].offset as usize)?;
    let stride_col_dst = read_le_u32(ptx_kernargs, a[17].offset as usize)?;
    let channel_ratio = read_le_u32(ptx_kernargs, a[18].offset as usize + 8)?.max(1);
    let nchannels_y = read_le_u32(ptx_kernargs, a[19].offset as usize + 8)?.max(1);
    let stride_channel_x = read_le_u32(ptx_kernargs, a[20].offset as usize)?;
    let stride_channel_y = read_le_u32(ptx_kernargs, a[21].offset as usize)?;
    let stride_channel_dst = read_le_u32(ptx_kernargs, a[22].offset as usize)?;
    let sample_ratio = read_le_u32(ptx_kernargs, a[23].offset as usize + 8)?.max(1);
    let nsamples_y = read_le_u32(ptx_kernargs, a[24].offset as usize + 8)?.max(1);
    let stride_sample_x = read_le_u32(ptx_kernargs, a[25].offset as usize)?;
    let stride_sample_y = read_le_u32(ptx_kernargs, a[26].offset as usize)?;
    let stride_sample_dst = read_le_u32(ptx_kernargs, a[27].offset as usize)?;
    let ntj_arg = read_le_u32(ptx_kernargs, a[28].offset as usize + 8)?;

    let qk = parsed.qtype.qk();
    let ncols_x = k_blocks_x.checked_mul(qk)?;
    if k_blocks_x == 0 || !ncols_x.is_multiple_of(128) || nrows_x == 0 || ncols_dst == 0 {
        return None;
    }
    if parsed.has_fusion && !matches!(glu_op, 1 | 2 | 3 | 6) {
        return None;
    }
    if is_moe && (ntj_arg == 0 || tmp_fixup_ptr != 0) {
        return None;
    }

    let use_glu = parsed.has_fusion && x_gate_ptr != 0;
    let variant = if is_moe {
        if use_glu {
            if std::env::var("AMDA_MMQ_MOE_GLU").as_deref() == Ok("0") {
                return None;
            }
            if is_cdna && std::env::var("AMDA_MMQ_MOE_GLU_DB").as_deref() != Ok("1") {
                MmqTileVariant::IdGluT64x32Sb
            } else {
                MmqTileVariant::IdGluT64x32
            }
        } else if parsed.upstream_j <= 32 {
            if is_cdna && std::env::var("AMDA_MMQ_MOE_ID_DB").as_deref() != Ok("1") {
                MmqTileVariant::IdT64x32Sb
            } else {
                MmqTileVariant::IdT64x32
            }
        } else {
            MmqTileVariant::IdT64x64
        }
    } else if use_glu {
        MmqTileVariant::GluT64x64
    } else if is_cdna {
        if ncols_dst >= 256 && nrows_x >= 8192 {
            if std::env::var("AMDA_MMQ_DENSE_SB").as_deref() != Ok("0")
                && MmqTileVariant::T128x64.uses_double_buffer(MmqArch::CdnaMfma, parsed.qtype)
                && MmqTileVariant::T128x64Sb.total_lds_bytes(MmqArch::CdnaMfma, parsed.qtype)
                    <= 32_768
            {
                MmqTileVariant::T128x64Sb
            } else {
                MmqTileVariant::T128x64
            }
        } else if (ncols_dst >= 256 && nrows_x >= 512) || (ncols_dst >= 128 && nrows_x >= 1024) {
            if std::env::var("AMDA_MMQ_T64_SB").as_deref() == Ok("1") {
                MmqTileVariant::T64x64Sb
            } else {
                MmqTileVariant::T64x64
            }
        } else if std::env::var("AMDA_MMQ_T64_SB").as_deref() == Ok("1") {
            MmqTileVariant::T64x32Sb
        } else {
            MmqTileVariant::T64x32
        }
    } else if ncols_dst >= 256 && nrows_x >= 1024 {
        MmqTileVariant::T128x64
    } else {
        MmqTileVariant::T64x32
    };

    let n_tiles_m = nrows_x.div_ceil(variant.bm());
    let moe_sub_j = if is_moe {
        parsed.upstream_j.max(1).div_ceil(variant.bn()).max(1)
    } else {
        1
    };
    let n_tiles_n = if is_moe {
        ntj_arg.checked_mul(moe_sub_j)?
    } else {
        ncols_dst.div_ceil(variant.bn())
    };
    let n_chunks = match parsed.qtype {
        GgmlMmQuantType::Q4_0 | GgmlMmQuantType::Q4_1 | GgmlMmQuantType::Q8_0 | GgmlMmQuantType::Iq4Nl => {
            k_blocks_x >> 2
        }
        GgmlMmQuantType::Q4K | GgmlMmQuantType::Q5K | GgmlMmQuantType::Q6K | GgmlMmQuantType::Iq4Xs => {
            k_blocks_x << 1
        }
    };
    let base_ctas = n_tiles_m.saturating_mul(n_tiles_n);
    let sk_cutoff = ((cu_count.saturating_mul(3)) / 4).max(1);
    let cu_target = cu_count.saturating_mul(2);
    let sk_min_chunks = std::env::var("AMDA_MMQ_SPLITK_MIN_CHUNKS")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(16);
    let split_k = if !is_moe
        && is_cdna
        && cu_count > 0
        && !use_glu
        && nchannels_y == 1
        && nsamples_y == 1
        && base_ctas < sk_cutoff
        && n_chunks >= sk_min_chunks
        && std::env::var("AMDA_MMQ_DISABLE_SPLIT_K").as_deref() != Ok("1")
    {
        let chunk_cap = if n_chunks < 64 {
            (n_chunks / 8).min(8)
        } else {
            (n_chunks / 32).min(8)
        };
        let sk = cu_target
            .div_ceil(base_ctas.max(1))
            .clamp(2, 8)
            .min(chunk_cap);
        if sk >= 2 && n_chunks >= sk * 2 {
            sk
        } else {
            1
        }
    } else {
        1
    };
    let dst_clear_words = if split_k > 1 {
        ncols_dst
            .saturating_sub(1)
            .checked_mul(stride_col_dst)?
            .checked_add(nrows_x)? as usize
    } else {
        0
    };
    let grid_z = if is_moe {
        1
    } else {
        nchannels_y.checked_mul(nsamples_y)?.checked_mul(split_k)?
    };
    let ka_glu_op = if use_glu {
        glu_op & 0xFFFF
    } else if split_k > 1 {
        split_k << 16
    } else {
        0
    };
    let mut ka = pack_ggml_mmq_kernargs(
        x_ptr,
        if use_glu { x_gate_ptr } else { 0 },
        y_ptr,
        dst_ptr,
        k_blocks_x,
        nrows_x,
        ncols_dst,
        stride_row_x,
        ncols_y,
        stride_col_dst,
        channel_ratio,
        nchannels_y,
        stride_channel_x,
        stride_channel_y,
        stride_channel_dst,
        sample_ratio,
        stride_sample_x,
        stride_sample_y,
        stride_sample_dst,
        n_tiles_m,
        n_tiles_n,
        ka_glu_op,
        if use_glu { glu_limit } else { 0.0 },
    );
    if is_moe {
        let moe_n_seams = if parsed.upstream_j == 16
            && moe_sub_j == 1
            && variant.bn() == 32
            && std::env::var("AMDA_MMQ_MOE_COALESCE").as_deref() != Ok("0")
        {
            let n_seams_est = ncols_y.div_ceil(16);
            if n_seams_est >= 1
                && ntj_arg > n_seams_est
                && (ntj_arg - n_seams_est) >= 2
                && (ntj_arg - n_seams_est) <= 4096
            {
                n_seams_est
            } else {
                0
            }
        } else {
            0
        };
        ka[104..112].copy_from_slice(&ids_dst_ptr.to_le_bytes());
        ka[112..120].copy_from_slice(&tile_spec_ptr.to_le_bytes());
        ka[120..124].copy_from_slice(&moe_sub_j.to_le_bytes());
        ka[124..128].copy_from_slice(&moe_n_seams.to_le_bytes());
    }

    Some(DecodedGgmlMmqLaunch {
        variant,
        qtype: parsed.qtype,
        grid_dim: [n_tiles_m, n_tiles_n, grid_z],
        block_dim: [GGML_MMQ_THREADS, 1, 1],
        dst_ptr,
        tmp_fixup_ptr,
        x_ptr,
        x_gate_ptr: if use_glu { x_gate_ptr } else { 0 },
        y_ptr,
        ncols_x,
        nrows_x,
        ncols_dst,
        stride_row_x,
        stride_col_dst,
        nchannels_y,
        nsamples_y,
        stride_sample_y,
        stride_channel_y,
        ncols_y,
        split_k,
        dst_clear_words,
        is_moe,
        is_bf16_dst: false,
        kernarg: ka,
    })
}

fn read_le_i32(buf: &[u8], off: usize) -> Option<i32> {
    Some(read_le_u32(buf, off)? as i32)
}

fn read_le_i64(buf: &[u8], off: usize) -> Option<i64> {
    Some(read_le_u64(buf, off)? as i64)
}

fn byte_stride_to_blocks(byte_stride: i64, block_bytes: u32) -> Option<u32> {
    let bb = i64::from(block_bytes);
    if bb <= 0 || byte_stride < 0 || byte_stride % bb != 0 {
        return None;
    }
    u32::try_from(byte_stride / bb).ok()
}

/// Decodes and validates an upstream `mul_mat_q_few` (`19`-arg `mmq-few.cu` ABI) launch.
pub fn decode_ggml_mmq_few_launch(
    parsed: ParsedGgmlMmqFewSymbol,
    meta: &KernelMetadata,
    grid_dim: [u32; 3],
    ptx_kernargs: &[u8],
) -> Option<DecodedGgmlMmqLaunch> {
    decode_ggml_mmq_few_launch_for_target(parsed, meta, grid_dim, ptx_kernargs, 0, false)
}

/// Target-aware decoder for upstream `mul_mat_q_few` (`mmq-few.cu:735`, `19` args, `120` B).
pub fn decode_ggml_mmq_few_launch_for_target(
    parsed: ParsedGgmlMmqFewSymbol,
    meta: &KernelMetadata,
    grid_dim: [u32; 3],
    ptx_kernargs: &[u8],
    cu_count: u32,
    is_cdna: bool,
) -> Option<DecodedGgmlMmqLaunch> {
    const EXPECTED_SIZES: [u32; 19] = [
        8, 8, 8, 8, 8, 4, 4, 4, 8, 4, 4, 8, 4, 4, 8, 4, 1, 8, 4,
    ];
    let a = &meta.args;
    if a.len() != EXPECTED_SIZES.len()
        || !a.iter().zip(EXPECTED_SIZES).all(|(arg, sz)| arg.size == sz)
        || !matches!(
            parsed.qtype,
            GgmlMmQuantType::Q8_0
                | GgmlMmQuantType::Q4K
                | GgmlMmQuantType::Q5K
                | GgmlMmQuantType::Q6K
                | GgmlMmQuantType::Iq4Xs
        )
    {
        return None;
    }
    let x_ptr = read_le_u64(ptx_kernargs, a[0].offset as usize)?;
    let y_ptr = read_le_u64(ptx_kernargs, a[1].offset as usize)?;
    let y_scale = read_le_u64(ptx_kernargs, a[2].offset as usize)?;
    let x_scale = read_le_u64(ptx_kernargs, a[3].offset as usize)?;
    let dst_ptr = read_le_u64(ptx_kernargs, a[4].offset as usize)?;
    let nunits_i32 = read_le_i32(ptx_kernargs, a[5].offset as usize)?;
    let nrows_x_i32 = read_le_i32(ptx_kernargs, a[6].offset as usize)?;
    let ncols_dst_i32 = read_le_i32(ptx_kernargs, a[7].offset as usize)?;
    let stride_row_x_bytes = read_le_i64(ptx_kernargs, a[8].offset as usize)?;
    let stride_col_dst_i32 = read_le_i32(ptx_kernargs, a[9].offset as usize)?;
    let channel_ratio_i32 = read_le_i32(ptx_kernargs, a[10].offset as usize)?;
    let stride_channel_x_bytes = read_le_i64(ptx_kernargs, a[11].offset as usize)?;
    let stride_channel_dst_i32 = read_le_i32(ptx_kernargs, a[12].offset as usize)?;
    let sample_ratio_i32 = read_le_i32(ptx_kernargs, a[13].offset as usize)?;
    let stride_sample_x_bytes = read_le_i64(ptx_kernargs, a[14].offset as usize)?;
    let stride_sample_dst_i32 = read_le_i32(ptx_kernargs, a[15].offset as usize)?;
    let _x_is_constant = *ptx_kernargs.get(a[16].offset as usize)?;
    let pairs_ptr = read_le_u64(ptx_kernargs, a[17].offset as usize)?;
    let type_dst = read_le_u32(ptx_kernargs, a[18].offset as usize)?;

    if x_ptr == 0
        || y_ptr == 0
        || dst_ptr == 0
        || y_scale != 0
        || x_scale != 0
        || nunits_i32 <= 0
        || nrows_x_i32 <= 0
        || ncols_dst_i32 <= 0
        || stride_col_dst_i32 < 0
        || stride_channel_dst_i32 < 0
        || stride_sample_dst_i32 < 0
        || !matches!(type_dst, 0 | 30)
    {
        return None;
    }
    let is_bf16_dst = type_dst == 30;
    let dst_align = if is_bf16_dst { 2u64 } else { 4u64 };
    if !dst_ptr.is_multiple_of(dst_align) || !y_ptr.is_multiple_of(16) {
        return None;
    }

    let nunits = nunits_i32 as u32;
    let nrows_x = nrows_x_i32 as u32;
    let ncols_dst = ncols_dst_i32 as u32;
    let stride_col_dst = stride_col_dst_i32 as u32;
    let stride_channel_dst = stride_channel_dst_i32 as u32;
    let stride_sample_dst = stride_sample_dst_i32 as u32;

    let block_bytes = parsed.qtype.block_bytes();
    let stride_row_x = byte_stride_to_blocks(stride_row_x_bytes, block_bytes)?;
    let stride_channel_x = byte_stride_to_blocks(stride_channel_x_bytes, block_bytes)?;
    let stride_sample_x = byte_stride_to_blocks(stride_sample_x_bytes, block_bytes)?;

    let ncols_x = nunits.checked_mul(256)?;
    let qk = parsed.qtype.qk();
    if qk == 0 || !ncols_x.is_multiple_of(qk) {
        return None;
    }
    let k_blocks_x = ncols_x / qk;
    let n_chunks = nunits.checked_mul(2)?;

    let (variant, n_tiles_m, n_tiles_n, nchannels_y, nsamples_y, channel_ratio, sample_ratio, ncols_y) =
        if parsed.has_ids {
            if pairs_ptr == 0
                || !pairs_ptr.is_multiple_of(4)
                || parsed.ncg != 1
                || parsed.nmt != 1
                || grid_dim[1] == 0
                || grid_dim[2] != 1
            {
                return None;
            }
            let n_tiles_m = nrows_x.div_ceil(MmqTileVariant::FewIdT64x32Sb.bm());
            if n_tiles_m > 0xFFFF {
                return None;
            }
            (
                MmqTileVariant::FewIdT64x32Sb,
                n_tiles_m,
                grid_dim[1],
                1u32,
                1u32,
                1u32,
                1u32,
                8u32,
            )
        } else {
            if pairs_ptr != 0
                || !(1..=3).contains(&parsed.ncg)
                || ncols_dst > 24
                || ncols_dst.div_ceil(8) != parsed.ncg
                || channel_ratio_i32 <= 0
                || sample_ratio_i32 <= 0
                || grid_dim[1] == 0
                || grid_dim[2] == 0
            {
                return None;
            }
            let n_tiles_m = nrows_x.div_ceil(MmqTileVariant::FewT64x32Sb.bm());
            if n_tiles_m > 0xFFFF {
                return None;
            }
            (
                MmqTileVariant::FewT64x32Sb,
                n_tiles_m,
                1u32,
                grid_dim[1],
                grid_dim[2],
                channel_ratio_i32 as u32,
                sample_ratio_i32 as u32,
                parsed.ncg * 8,
            )
        };

    let base_ctas = n_tiles_m.saturating_mul(n_tiles_n);
    let sk_cutoff = ((cu_count.saturating_mul(3)) / 4).max(1);
    let cu_target = cu_count.saturating_mul(2);
    let sk_min_chunks = std::env::var("AMDA_MMQ_SPLITK_MIN_CHUNKS")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(16);
    let split_k = if !parsed.has_ids
        && !is_bf16_dst
        && is_cdna
        && cu_count > 0
        && nchannels_y == 1
        && nsamples_y == 1
        && stride_col_dst >= nrows_x
        && dst_ptr.is_multiple_of(4)
        && base_ctas < sk_cutoff
        && n_chunks >= sk_min_chunks
        && std::env::var("AMDA_MMQ_DISABLE_SPLIT_K").as_deref() != Ok("1")
    {
        let chunk_cap = if n_chunks < 64 {
            (n_chunks / 8).min(8)
        } else {
            (n_chunks / 32).min(8)
        };
        let sk = cu_target
            .div_ceil(base_ctas.max(1))
            .clamp(2, 8)
            .min(chunk_cap);
        if sk >= 2 && n_chunks >= sk * 2 {
            sk
        } else {
            1
        }
    } else {
        1
    };
    let dst_clear_words = if split_k > 1 {
        ncols_dst
            .saturating_sub(1)
            .checked_mul(stride_col_dst)?
            .checked_add(nrows_x)? as usize
    } else {
        0
    };
    let grid_z = if parsed.has_ids {
        1
    } else {
        nchannels_y.checked_mul(nsamples_y)?.checked_mul(split_k)?
    };
    let ka_glu_op = if split_k > 1 { split_k << 16 } else { 0 };
    let mut ka = pack_ggml_mmq_kernargs(
        x_ptr,
        0,
        y_ptr,
        dst_ptr,
        k_blocks_x,
        nrows_x,
        ncols_dst,
        stride_row_x,
        ncols_y,
        stride_col_dst,
        channel_ratio,
        nchannels_y,
        stride_channel_x,
        0,
        stride_channel_dst,
        sample_ratio,
        stride_sample_x,
        0,
        stride_sample_dst,
        n_tiles_m,
        if parsed.has_ids { 1 } else { n_tiles_n },
        ka_glu_op,
        0.0,
    );
    if parsed.has_ids {
        ka[104..112].copy_from_slice(&pairs_ptr.to_le_bytes());
    }
    ka[124..128].copy_from_slice(&u32::from(is_bf16_dst).to_le_bytes());

    Some(DecodedGgmlMmqLaunch {
        variant,
        qtype: parsed.qtype,
        grid_dim: [n_tiles_m, n_tiles_n, grid_z],
        block_dim: [GGML_MMQ_THREADS, 1, 1],
        dst_ptr,
        tmp_fixup_ptr: 0,
        x_ptr,
        x_gate_ptr: 0,
        y_ptr,
        ncols_x,
        nrows_x,
        ncols_dst,
        stride_row_x,
        stride_col_dst,
        nchannels_y,
        nsamples_y,
        stride_sample_y: 0,
        stride_channel_y: 0,
        ncols_y,
        split_k,
        dst_clear_words,
        is_moe: parsed.has_ids,
        is_bf16_dst,
        kernarg: ka,
    })
}

/// Packs the `104`-byte kernarg payload for [`ggml_mmq_kernel_name`].
#[allow(clippy::too_many_arguments)]
pub fn pack_ggml_mmq_kernargs(
    x_ptr: u64,
    x_gate_ptr: u64,
    y_ptr: u64,
    dst_ptr: u64,
    k_blocks_x: u32,
    nrows_x: u32,
    ncols_dst: u32,
    stride_row_x: u32,
    ncols_y: u32,
    stride_col_dst: u32,
    channel_ratio: u32,
    nchannels_y: u32,
    stride_channel_x: u32,
    stride_channel_y: u32,
    stride_channel_dst: u32,
    sample_ratio: u32,
    stride_sample_x: u32,
    stride_sample_y: u32,
    stride_sample_dst: u32,
    n_tiles_m: u32,
    n_tiles_n: u32,
    glu_op: u32,
    glu_limit: f32,
) -> [u8; GGML_MMQ_KERNARG_BYTES as usize] {
    let mut ka = [0u8; GGML_MMQ_KERNARG_BYTES as usize];
    ka[0..8].copy_from_slice(&x_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&x_gate_ptr.to_le_bytes());
    ka[16..24].copy_from_slice(&y_ptr.to_le_bytes());
    ka[24..32].copy_from_slice(&dst_ptr.to_le_bytes());
    ka[32..36].copy_from_slice(&k_blocks_x.to_le_bytes());
    ka[36..40].copy_from_slice(&nrows_x.to_le_bytes());
    ka[40..44].copy_from_slice(&ncols_dst.to_le_bytes());
    ka[44..48].copy_from_slice(&stride_row_x.to_le_bytes());
    ka[48..52].copy_from_slice(&ncols_y.to_le_bytes());
    ka[52..56].copy_from_slice(&stride_col_dst.to_le_bytes());
    ka[56..60].copy_from_slice(&channel_ratio.to_le_bytes());
    ka[60..64].copy_from_slice(&nchannels_y.to_le_bytes());
    ka[64..68].copy_from_slice(&stride_channel_x.to_le_bytes());
    ka[68..72].copy_from_slice(&stride_channel_y.to_le_bytes());
    ka[72..76].copy_from_slice(&stride_channel_dst.to_le_bytes());
    ka[76..80].copy_from_slice(&sample_ratio.to_le_bytes());
    ka[80..84].copy_from_slice(&stride_sample_x.to_le_bytes());
    ka[84..88].copy_from_slice(&stride_sample_y.to_le_bytes());
    ka[88..92].copy_from_slice(&stride_sample_dst.to_le_bytes());
    // Note: keep total `104` B by encoding `(n_tiles_m, n_tiles_n)` + `(glu_op, glu_limit)`:
    // wait: 88..92 = stride_sample_dst, 92..96 = glu_op, 96..100 = glu_limit, 100..104 = grid_pack?
    // Even cleaner: gridDim.x / gridDim.y ARE passed in dispatch packet, or encode n_tiles_n in bits!
    // Actually n_tiles_m and n_tiles_n <= 65535 fits in 16 bits each = 4 bytes (`92..96`)!
    let tile_mn_pack = (n_tiles_m & 0xFFFF) | ((n_tiles_n & 0xFFFF) << 16);
    ka[92..96].copy_from_slice(&tile_mn_pack.to_le_bytes());
    ka[96..100].copy_from_slice(&glu_op.to_le_bytes());
    ka[100..104].copy_from_slice(&glu_limit.to_bits().to_le_bytes());
    ka
}

fn ptr_arg(name: &str, offset: u32) -> KernelArgMetadata {
    KernelArgMetadata {
        name: name.to_owned(),
        size: 8,
        offset,
        value_kind: ValueKind::GlobalBuffer,
    }
}

fn val32_arg(name: &str, offset: u32) -> KernelArgMetadata {
    KernelArgMetadata {
        name: name.to_owned(),
        size: 4,
        offset,
        value_kind: ValueKind::ByValue,
    }
}

/// Returns HSA metadata for one native `(variant, qtype)` matrix-core MMQ kernel.
pub fn ggml_mmq_kernel_metadata(
    target: IsaTarget,
    variant: MmqTileVariant,
    qtype: GgmlMmQuantType,
) -> KernelMetadata {
    let name = ggml_mmq_kernel_name(variant, qtype);
    let lds_fixed = MmqArch::from_target(target)
        .map_or(variant.lds_bytes(qtype) + variant.ids_lds_bytes(), |a| {
            variant.total_lds_bytes(a, qtype)
        });
    KernelMetadata {
        symbol: format!("{name}.kd"),
        name,
        kernarg_segment_size: GGML_MMQ_KERNARG_BYTES,
        group_segment_fixed_size: lds_fixed,
        private_segment_fixed_size: 0,
        wavefront_size: target.native_wave_size(),
        max_flat_workgroup_size: GGML_MMQ_THREADS,
        args: vec![
            ptr_arg("x_ptr", 0),
            ptr_arg("x_gate_ptr", 8),
            ptr_arg("y_ptr", 16),
            ptr_arg("dst_ptr", 24),
            val32_arg("k_blocks_x", 32),
            val32_arg("nrows_x", 36),
            val32_arg("ncols_dst", 40),
            val32_arg("stride_row_x", 44),
            val32_arg("ncols_y", 48),
            val32_arg("stride_col_dst", 52),
            val32_arg("channel_ratio", 56),
            val32_arg("nchannels_y", 60),
            val32_arg("stride_channel_x", 64),
            val32_arg("stride_channel_y", 68),
            val32_arg("stride_channel_dst", 72),
            val32_arg("sample_ratio", 76),
            val32_arg("stride_sample_x", 80),
            val32_arg("stride_sample_y", 84),
            val32_arg("stride_sample_dst", 88),
            val32_arg("tile_mn_pack", 92),
            val32_arg("glu_op", 96),
            val32_arg("glu_limit", 100),
            ptr_arg("ids_dst_ptr", 104),
            ptr_arg("tile_spec_ptr", 112),
            val32_arg("moe_sub_j", 120),
            val32_arg("_moe_pad", 124),
        ],
    }
}

/// Ordered [`KernelMetadata`] list for all 15 native MMQ kernels on `target`.
pub fn mmq_module_kernel_metadata_list(target: IsaTarget) -> Vec<KernelMetadata> {
    let mut metas = Vec::with_capacity(MMQ_KERNEL_COUNT);
    for variant in MmqTileVariant::ALL {
        for qtype in GgmlMmQuantType::MMQ_ALL {
            metas.push(ggml_mmq_kernel_metadata(target, variant, qtype));
        }
    }
    metas
}

/// Generates the full AMDGPU LLVM IR module for all 15 native matrix-core MMQ kernels on `target`.
pub fn emit_mmq_module_llvm_ir(target: IsaTarget) -> Result<String, CompileError> {
    let arch = MmqArch::from_target(target).ok_or_else(|| {
        CompileError::LoweringError(format!(
            "target {target} lacks INT8 MFMA/WMMA support for native MMQ"
        ))
    })?;
    let mut out = String::with_capacity(192 * 1024);
    let _ = writeln!(out, "; Native AMDA Matrix-Core MMQ module for {target}");
    let _ = writeln!(out, "target datalayout = \"{MMQ_DATALAYOUT}\"");
    let _ = writeln!(out, "target triple = \"amdgcn-amd-amdhsa\"\n");

    out.push_str(
        "declare i32 @llvm.amdgcn.workitem.id.x() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.x() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.y() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.z() #1\n\
         declare void @llvm.amdgcn.s.barrier() #2\n\
         declare void @llvm.amdgcn.sched.group.barrier(i32 immarg, i32 immarg, i32 immarg) #2\n\
         declare i32 @llvm.fshl.i32(i32, i32, i32) #1\n\
         declare i32 @llvm.amdgcn.perm(i32, i32, i32) #1\n\
         declare float @llvm.fma.f32(float, float, float) #1\n\
         declare float @llvm.exp2.f32(float) #1\n\
         declare float @llvm.minnum.f32(float, float) #1\n\
         declare float @llvm.maxnum.f32(float, float) #1\n",
    );
    match arch {
        MmqArch::CdnaMfma => {
            out.push_str(
                "declare <4 x i32> @llvm.amdgcn.mfma.i32.16x16x32.i8(i64, i64, <4 x i32>, i32 immarg, i32 immarg, i32 immarg) #1\n\n",
            );
        }
        MmqArch::Gfx11Wmma => {
            out.push_str(
                "declare <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8(i1 immarg, <4 x i32>, i1 immarg, <4 x i32>, <8 x i32>, i1 immarg) #1\n\n",
            );
        }
        MmqArch::Gfx12Wmma => {
            out.push_str(
                "declare <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8(i1 immarg, <2 x i32>, i1 immarg, <2 x i32>, <8 x i32>, i1 immarg) #1\n\n",
            );
        }
    }

    for variant in MmqTileVariant::ALL {
        for qtype in GgmlMmQuantType::MMQ_ALL {
            emit_mmq_kernel(&mut out, arch, variant, qtype);
        }
    }

    let ws = arch.wave_size();
    let _ = write!(
        out,
        "attributes #0 = {{ \"amdgpu-flat-work-group-size\"=\"{GGML_MMQ_THREADS},{GGML_MMQ_THREADS}\" \"amdgpu-waves-per-eu\"=\"1,4\" }}\n\
         attributes #1 = {{ nounwind readnone speculatable willreturn }}\n\
         attributes #2 = {{ convergent nounwind }}\n\
         attributes #3 = {{ \"amdgpu-flat-work-group-size\"=\"{GGML_MMQ_THREADS},{GGML_MMQ_THREADS}\" \"amdgpu-waves-per-eu\"=\"1,2\" }}\n\
         attributes #4 = {{ \"amdgpu-flat-work-group-size\"=\"{GGML_MMQ_THREADS},{GGML_MMQ_THREADS}\" \"amdgpu-waves-per-eu\"=\"2,4\" }}\n\
         !amda.mmq.wave = !{{!0}}\n\
         !0 = !{{i32 {ws}}}\n\
         !1 = distinct !{{!1, !2}}\n\
         !2 = !{{!\"llvm.loop.unroll.disable\"}}\n\
         !3 = !{{}}\n"
    );
    Ok(out)
}

fn emit_mmq_kernel(
    out: &mut String,
    arch: MmqArch,
    variant: MmqTileVariant,
    qtype: GgmlMmQuantType,
) {
    let kname = ggml_mmq_kernel_name(variant, qtype);
    let bm = variant.bm();
    let bn = variant.bn();
    let copies = if variant.has_glu() { 2 } else { 1 };
    let double_buf = variant.uses_double_buffer(arch, qtype);
    let lds_mult = if double_buf { 2u32 } else { 1u32 };
    let lds_a_sz = bm * LDS_ROW_STRIDE_I32;
    let lds_da_sz = MmqTileVariant::da_slices(qtype) * bm;
    let lds_ma_sz = 4 * bm;
    let lds_b_sz = bn * LDS_ROW_STRIDE_I32;
    let lds_db_sz = 4 * bn;

    for idx in 0..copies {
        let sfx = if idx == 0 { "" } else { "_g" };
        let _ = writeln!(
            out,
            "@{kname}.lds_a{sfx} = internal unnamed_addr addrspace(3) global [{} x i32] poison, align 16",
            lds_a_sz * lds_mult
        );
        let _ = writeln!(
            out,
            "@{kname}.lds_da{sfx} = internal unnamed_addr addrspace(3) global [{} x float] poison, align 16",
            lds_da_sz * lds_mult
        );
        if MmqTileVariant::has_x_min(qtype) {
            let _ = writeln!(
                out,
                "@{kname}.lds_ma{sfx} = internal unnamed_addr addrspace(3) global [{} x float] poison, align 16",
                lds_ma_sz * lds_mult
            );
        }
    }
    let _ = writeln!(
        out,
        "@{kname}.lds_b = internal unnamed_addr addrspace(3) global [{} x i32] poison, align 16",
        lds_b_sz * lds_mult
    );
    let _ = writeln!(
        out,
        "@{kname}.lds_db = internal unnamed_addr addrspace(3) global [{} x float] poison, align 16",
        lds_db_sz * lds_mult
    );
    if MmqTileVariant::y_uses_ds4(qtype) {
        let _ = writeln!(
            out,
            "@{kname}.lds_sb = internal unnamed_addr addrspace(3) global [{} x float] poison, align 16",
            lds_db_sz * lds_mult
        );
    }
    if variant.is_moe() {
        let _ = writeln!(
            out,
            "@{kname}.lds_ids = internal unnamed_addr addrspace(3) global [{bn} x i32] poison, align 16"
        );
    }

    let kernel_attr = if matches!(variant, MmqTileVariant::T128x64 | MmqTileVariant::T128x64Sb)
        && qtype == GgmlMmQuantType::Q6K
    {
        "#3"
    } else if (matches!(
        variant,
        MmqTileVariant::T64x32Sb
            | MmqTileVariant::T64x64Sb
            | MmqTileVariant::IdT64x32Sb
            | MmqTileVariant::IdGluT64x32Sb
            | MmqTileVariant::FewT64x32Sb
            | MmqTileVariant::FewIdT64x32Sb
    ) || (variant == MmqTileVariant::T128x64Sb
        && variant.total_lds_bytes(arch, qtype) <= 32_768))
        && arch == MmqArch::CdnaMfma
    {
        "#4"
    } else {
        "#0"
    };
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) noalias readonly %x_ptr, \
         ptr addrspace(1) noalias readonly %x_gate_ptr, \
         ptr addrspace(1) noalias readonly %y_ptr, \
         ptr addrspace(1) writeonly %dst_ptr, \
         i32 %k_blocks_x, i32 %nrows_x, i32 %ncols_dst, \
         i32 %stride_row_x, i32 %ncols_y, i32 %stride_col_dst, \
         i32 %channel_ratio, i32 %nchannels_y, \
         i32 %stride_channel_x, i32 %stride_channel_y, i32 %stride_channel_dst, \
         i32 %sample_ratio, \
         i32 %stride_sample_x, i32 %stride_sample_y, i32 %stride_sample_dst, \
         i32 %tile_mn_pack, i32 %glu_op, float %glu_limit, \
         ptr addrspace(1) noalias readonly %ids_dst_ptr, \
         ptr addrspace(1) noalias readonly %tile_spec_ptr, \
         i32 %moe_sub_j, i32 %_moe_pad) {kernel_attr} {{"
    );

    let (sub_m, sub_n) = variant.sub_mn(arch);
    let acc_lanes = if arch == MmqArch::CdnaMfma { 4u32 } else { 8u32 };
    let supports_split_k = arch == MmqArch::CdnaMfma && !variant.has_glu() && !variant.is_moe();
    let unroll_ksub = arch == MmqArch::CdnaMfma
        && !((variant.has_glu()
            || matches!(variant, MmqTileVariant::T128x64 | MmqTileVariant::T128x64Sb))
            && qtype == GgmlMmQuantType::Q6K);

    // Entry: guard empty M/N so row-0/col-0 are valid for branchless loads, then WGM=8 swizzle or MoE tile_spec / pairs
    let mut few_batch_z_var: Option<&'static str> = None;
    if variant == MmqTileVariant::FewIdT64x32Sb {
        let _ = write!(
            out,
            "entry:\n\
             \x20 %m_zero = icmp eq i32 %nrows_x, 0\n\
             \x20 %n_zero = icmp eq i32 %ncols_dst, 0\n\
             \x20 %empty_mn = or i1 %m_zero, %n_zero\n\
             \x20 br i1 %empty_mn, label %exit_ret, label %entry_ok\n\n\
             entry_ok:\n\
             \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
             \x20 %bidx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
             \x20 %bidy = call i32 @llvm.amdgcn.workgroup.id.y()\n\
             \x20 %bidy64 = zext i32 %bidy to i64\n\
             \x20 %pair_off = mul i64 %bidy64, 10\n\
             \x20 %pair_p = getelementptr inbounds i32, ptr addrspace(1) %ids_dst_ptr, i64 %pair_off\n\
             \x20 %expert = load i32, ptr addrspace(1) %pair_p, align 4\n\
             \x20 %jsup_p = getelementptr inbounds i32, ptr addrspace(1) %pair_p, i64 1\n\
             \x20 %j_sup = load i32, ptr addrspace(1) %jsup_p, align 4\n\
             \x20 %has_cols = icmp sgt i32 %j_sup, 0\n\
             \x20 br i1 %has_cols, label %moe_active, label %exit_ret\n\n\
             moe_active:\n\
             \x20 %tid_in_bn = icmp ult i32 %tid, %j_sup\n\
             \x20 br i1 %tid_in_bn, label %moe_load_id, label %moe_after_id\n\n\
             moe_load_id:\n\
             \x20 %tid64 = zext i32 %tid to i64\n\
             \x20 %e_off = add i64 %tid64, 2\n\
             \x20 %id_gp = getelementptr inbounds i32, ptr addrspace(1) %pair_p, i64 %e_off\n\
             \x20 %id_val = load i32, ptr addrspace(1) %id_gp, align 4\n\
             \x20 %id_lp = getelementptr inbounds i32, ptr addrspace(3) @{kname}.lds_ids, i32 %tid\n\
             \x20 store i32 %id_val, ptr addrspace(3) %id_lp, align 4\n\
             \x20 br label %moe_after_id\n\n\
             moe_after_id:\n\
             \x20 fence syncscope(\"workgroup\") release\n\
             \x20 call void @llvm.amdgcn.s.barrier()\n\
             \x20 fence syncscope(\"workgroup\") acquire\n\
             \x20 %row_base = mul i32 %bidx, {bm}\n\
             \x20 %col_base = add i32 0, 0\n\
             \x20 %sub_high = add i32 %j_sup, 0\n\
             \x20 %exp64 = sext i32 %expert to i64\n\
             \x20 %srx64 = zext i32 %stride_row_x to i64\n\
             \x20 %scx64 = zext i32 %stride_channel_x to i64\n\
             \x20 %x_batch_blk = mul i64 %exp64, %scx64\n\
             \x20 %scd64 = zext i32 %stride_col_dst to i64\n\
             \x20 %scdst64 = zext i32 %stride_channel_dst to i64\n\
             \x20 %dst_batch = add i64 0, 0\n"
        );
    } else if variant.is_moe() {
        let _ = write!(
            out,
            "entry:\n\
             \x20 %m_zero = icmp eq i32 %nrows_x, 0\n\
             \x20 %n_zero = icmp eq i32 %ncols_dst, 0\n\
             \x20 %empty_mn = or i1 %m_zero, %n_zero\n\
             \x20 br i1 %empty_mn, label %exit_ret, label %entry_ok\n\n\
             entry_ok:\n\
             \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
             \x20 %bidx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
             \x20 %bidy = call i32 @llvm.amdgcn.workgroup.id.y()\n\
             \x20 %subj_pos = icmp ugt i32 %moe_sub_j, 0\n\
             \x20 %subj_safe = select i1 %subj_pos, i32 %moe_sub_j, i32 1\n\
             \x20 %jt = udiv i32 %bidy, %subj_safe\n\
             \x20 %j_sub = urem i32 %bidy, %subj_safe\n\
             \x20 %jt64 = zext i32 %jt to i64\n\
             \x20 %ts_p = getelementptr inbounds <4 x i32>, ptr addrspace(1) %tile_spec_ptr, i64 %jt64\n\
             \x20 %ts_v = load <4 x i32>, ptr addrspace(1) %ts_p, align 4\n\
             \x20 %expert = extractelement <4 x i32> %ts_v, i32 0\n\
             \x20 %col_low_ts = extractelement <4 x i32> %ts_v, i32 1\n\
             \x20 %col_high_ts = extractelement <4 x i32> %ts_v, i32 2\n"
        );
        if bn == 32 {
            // Option B: Expert-Coalesced J=32 for upstream ELi16E (`%_moe_pad == n_seams > 0`).
            // Leaves `tile_spec` bit-exact with upstream `mm_ids_helper_8`:
            //   tile_spec[0..n_seams]           = seam entries (`s = ceil_div(cl, 16)`, width <= 16)
            //   tile_spec[n_seams..n_seams+E]   = extra entries (indexed by `n_seams + expert`)
            let _ = write!(
                out,
                "  %has_ts_cols = icmp slt i32 %col_low_ts, %col_high_ts\n\
                 \x20 br i1 %has_ts_cols, label %moe_coal_chk, label %exit_ret\n\n\
                 moe_coal_chk:\n\
                 \x20 %coal_on = icmp ugt i32 %_moe_pad, 0\n\
                 \x20 %exp_nn = icmp sge i32 %expert, 0\n\
                 \x20 %coal_go = and i1 %coal_on, %exp_nn\n\
                 \x20 br i1 %coal_go, label %moe_coal_dispatch, label %moe_sub_calc\n\n\
                 moe_coal_dispatch:\n\
                 \x20 %is_seam_jt = icmp ult i32 %jt, %_moe_pad\n\
                 \x20 br i1 %is_seam_jt, label %moe_seam_par_pre, label %moe_extra_chk\n\n\
                 moe_seam_par_pre:\n\
                 \x20 br label %moe_seam_par_hdr\n\n\
                 moe_seam_par_hdr:\n\
                 \x20 %sp_k = phi i32 [ %jt, %moe_seam_par_pre ], [ %sp_km1, %moe_seam_par_step ]\n\
                 \x20 %sp_lo = phi i32 [ %col_low_ts, %moe_seam_par_pre ], [ %sp_p_lo, %moe_seam_par_step ]\n\
                 \x20 %sp_odd = phi i1 [ false, %moe_seam_par_pre ], [ %sp_odd_n, %moe_seam_par_step ]\n\
                 \x20 %sp_gt0 = icmp ugt i32 %sp_k, 0\n\
                 \x20 br i1 %sp_gt0, label %moe_seam_par_load, label %moe_seam_par_done\n\n\
                 moe_seam_par_load:\n\
                 \x20 %sp_km1 = sub i32 %sp_k, 1\n\
                 \x20 %sp_km1_64 = zext i32 %sp_km1 to i64\n\
                 \x20 %sp_pp = getelementptr inbounds <4 x i32>, ptr addrspace(1) %tile_spec_ptr, i64 %sp_km1_64\n\
                 \x20 %sp_pv = load <4 x i32>, ptr addrspace(1) %sp_pp, align 4\n\
                 \x20 %sp_p_ex = extractelement <4 x i32> %sp_pv, i32 0\n\
                 \x20 %sp_p_lo = extractelement <4 x i32> %sp_pv, i32 1\n\
                 \x20 %sp_p_hi = extractelement <4 x i32> %sp_pv, i32 2\n\
                 \x20 %sp_m0 = icmp eq i32 %sp_p_ex, %expert\n\
                 \x20 %sp_m1 = icmp eq i32 %sp_p_hi, %sp_lo\n\
                 \x20 %sp_m2 = icmp slt i32 %sp_p_lo, %sp_p_hi\n\
                 \x20 %sp_m01 = and i1 %sp_m0, %sp_m1\n\
                 \x20 %sp_match = and i1 %sp_m01, %sp_m2\n\
                 \x20 br i1 %sp_match, label %moe_seam_par_step, label %moe_seam_par_done\n\n\
                 moe_seam_par_step:\n\
                 \x20 %sp_odd_n = xor i1 %sp_odd, true\n\
                 \x20 br label %moe_seam_par_hdr\n\n\
                 moe_seam_par_done:\n\
                 \x20 br i1 %sp_odd, label %exit_ret, label %moe_seam_merge_next\n\n\
                 moe_seam_merge_next:\n\
                 \x20 %sn_idx = add i32 %jt, 1\n\
                 \x20 %sn_in = icmp ult i32 %sn_idx, %_moe_pad\n\
                 \x20 br i1 %sn_in, label %moe_seam_next_ld, label %moe_seam_merge_ex\n\n\
                 moe_seam_next_ld:\n\
                 \x20 %sn_idx64 = zext i32 %sn_idx to i64\n\
                 \x20 %sn_p = getelementptr inbounds <4 x i32>, ptr addrspace(1) %tile_spec_ptr, i64 %sn_idx64\n\
                 \x20 %sn_v = load <4 x i32>, ptr addrspace(1) %sn_p, align 4\n\
                 \x20 %sn_ex = extractelement <4 x i32> %sn_v, i32 0\n\
                 \x20 %sn_lo = extractelement <4 x i32> %sn_v, i32 1\n\
                 \x20 %sn_hi = extractelement <4 x i32> %sn_v, i32 2\n\
                 \x20 %sn_m0 = icmp eq i32 %sn_ex, %expert\n\
                 \x20 %sn_m1 = icmp eq i32 %sn_lo, %col_high_ts\n\
                 \x20 %sn_m2 = icmp slt i32 %sn_lo, %sn_hi\n\
                 \x20 %sn_span = sub i32 %sn_hi, %col_low_ts\n\
                 \x20 %sn_m3 = icmp sle i32 %sn_span, 32\n\
                 \x20 %sn_m01 = and i1 %sn_m0, %sn_m1\n\
                 \x20 %sn_m23 = and i1 %sn_m2, %sn_m3\n\
                 \x20 %sn_ok = and i1 %sn_m01, %sn_m23\n\
                 \x20 br i1 %sn_ok, label %moe_seam_take_next, label %moe_seam_merge_ex\n\n\
                 moe_seam_take_next:\n\
                 \x20 br label %moe_sub_calc\n\n\
                 moe_seam_merge_ex:\n\
                 \x20 %ntj_eff = lshr i32 %tile_mn_pack, 16\n\
                 \x20 %n_exp_c = sub i32 %ntj_eff, %_moe_pad\n\
                 \x20 %sx_in = icmp ult i32 %expert, %n_exp_c\n\
                 \x20 br i1 %sx_in, label %moe_seam_ex_ld, label %moe_sub_calc\n\n\
                 moe_seam_ex_ld:\n\
                 \x20 %sx_idx = add i32 %_moe_pad, %expert\n\
                 \x20 %sx_idx64 = zext i32 %sx_idx to i64\n\
                 \x20 %sx_p = getelementptr inbounds <4 x i32>, ptr addrspace(1) %tile_spec_ptr, i64 %sx_idx64\n\
                 \x20 %sx_v = load <4 x i32>, ptr addrspace(1) %sx_p, align 4\n\
                 \x20 %sx_ex = extractelement <4 x i32> %sx_v, i32 0\n\
                 \x20 %sx_lo = extractelement <4 x i32> %sx_v, i32 1\n\
                 \x20 %sx_hi = extractelement <4 x i32> %sx_v, i32 2\n\
                 \x20 %sx_m0 = icmp eq i32 %sx_ex, %expert\n\
                 \x20 %sx_m1 = icmp eq i32 %sx_lo, %col_high_ts\n\
                 \x20 %sx_m2 = icmp slt i32 %sx_lo, %sx_hi\n\
                 \x20 %sx_span = sub i32 %sx_hi, %col_low_ts\n\
                 \x20 %sx_m3 = icmp sle i32 %sx_span, 32\n\
                 \x20 %sx_m01 = and i1 %sx_m0, %sx_m1\n\
                 \x20 %sx_m23 = and i1 %sx_m2, %sx_m3\n\
                 \x20 %sx_ok = and i1 %sx_m01, %sx_m23\n\
                 \x20 %sx_hi_sel = select i1 %sx_ok, i32 %sx_hi, i32 %col_high_ts\n\
                 \x20 br label %moe_sub_calc\n\n\
                 moe_extra_chk:\n\
                 \x20 %ex_lo_ge16 = icmp sge i32 %col_low_ts, 16\n\
                 \x20 br i1 %ex_lo_ge16, label %moe_extra_slast, label %moe_sub_calc\n\n\
                 moe_extra_slast:\n\
                 \x20 %ex_lm1 = sub i32 %col_low_ts, 1\n\
                 \x20 %ex_sl = lshr i32 %ex_lm1, 4\n\
                 \x20 %ex_sl_in = icmp ult i32 %ex_sl, %_moe_pad\n\
                 \x20 br i1 %ex_sl_in, label %moe_extra_ld, label %moe_sub_calc\n\n\
                 moe_extra_ld:\n\
                 \x20 %ex_sl64 = zext i32 %ex_sl to i64\n\
                 \x20 %ex_sp = getelementptr inbounds <4 x i32>, ptr addrspace(1) %tile_spec_ptr, i64 %ex_sl64\n\
                 \x20 %ex_sv = load <4 x i32>, ptr addrspace(1) %ex_sp, align 4\n\
                 \x20 %ex_s_ex = extractelement <4 x i32> %ex_sv, i32 0\n\
                 \x20 %ex_s_lo = extractelement <4 x i32> %ex_sv, i32 1\n\
                 \x20 %ex_s_hi = extractelement <4 x i32> %ex_sv, i32 2\n\
                 \x20 %ex_m0 = icmp eq i32 %ex_s_ex, %expert\n\
                 \x20 %ex_m1 = icmp eq i32 %ex_s_hi, %col_low_ts\n\
                 \x20 %ex_m2 = icmp slt i32 %ex_s_lo, %ex_s_hi\n\
                 \x20 %ex_span = sub i32 %col_high_ts, %ex_s_lo\n\
                 \x20 %ex_m3 = icmp sle i32 %ex_span, 32\n\
                 \x20 %ex_m01 = and i1 %ex_m0, %ex_m1\n\
                 \x20 %ex_m23 = and i1 %ex_m2, %ex_m3\n\
                 \x20 %ex_ok = and i1 %ex_m01, %ex_m23\n\
                 \x20 br i1 %ex_ok, label %moe_extra_par_hdr, label %moe_sub_calc\n\n\
                 moe_extra_par_hdr:\n\
                 \x20 %ep_k = phi i32 [ %ex_sl, %moe_extra_ld ], [ %ep_km1, %moe_extra_par_step ]\n\
                 \x20 %ep_lo = phi i32 [ %ex_s_lo, %moe_extra_ld ], [ %ep_p_lo, %moe_extra_par_step ]\n\
                 \x20 %ep_odd = phi i1 [ false, %moe_extra_ld ], [ %ep_odd_n, %moe_extra_par_step ]\n\
                 \x20 %ep_gt0 = icmp ugt i32 %ep_k, 0\n\
                 \x20 br i1 %ep_gt0, label %moe_extra_par_load, label %moe_extra_par_done\n\n\
                 moe_extra_par_load:\n\
                 \x20 %ep_km1 = sub i32 %ep_k, 1\n\
                 \x20 %ep_km1_64 = zext i32 %ep_km1 to i64\n\
                 \x20 %ep_pp = getelementptr inbounds <4 x i32>, ptr addrspace(1) %tile_spec_ptr, i64 %ep_km1_64\n\
                 \x20 %ep_pv = load <4 x i32>, ptr addrspace(1) %ep_pp, align 4\n\
                 \x20 %ep_p_ex = extractelement <4 x i32> %ep_pv, i32 0\n\
                 \x20 %ep_p_lo = extractelement <4 x i32> %ep_pv, i32 1\n\
                 \x20 %ep_p_hi = extractelement <4 x i32> %ep_pv, i32 2\n\
                 \x20 %ep_m0 = icmp eq i32 %ep_p_ex, %expert\n\
                 \x20 %ep_m1 = icmp eq i32 %ep_p_hi, %ep_lo\n\
                 \x20 %ep_m2 = icmp slt i32 %ep_p_lo, %ep_p_hi\n\
                 \x20 %ep_m01 = and i1 %ep_m0, %ep_m1\n\
                 \x20 %ep_match = and i1 %ep_m01, %ep_m2\n\
                 \x20 br i1 %ep_match, label %moe_extra_par_step, label %moe_extra_par_done\n\n\
                 moe_extra_par_step:\n\
                 \x20 %ep_odd_n = xor i1 %ep_odd, true\n\
                 \x20 br label %moe_extra_par_hdr\n\n\
                 moe_extra_par_done:\n\
                 \x20 br i1 %ep_odd, label %moe_sub_calc, label %exit_ret\n\n\
                 moe_sub_calc:\n\
                 \x20 %col_high_eff = phi i32 [ %col_high_ts, %moe_coal_chk ], [ %sn_hi, %moe_seam_take_next ], [ %col_high_ts, %moe_seam_merge_ex ], [ %sx_hi_sel, %moe_seam_ex_ld ], [ %col_high_ts, %moe_extra_chk ], [ %col_high_ts, %moe_extra_slast ], [ %col_high_ts, %moe_extra_ld ], [ %col_high_ts, %moe_extra_par_done ]\n\
                 \x20 %sub_off = mul i32 %j_sub, {bn}\n\
                 \x20 %sub_low = add i32 %col_low_ts, %sub_off\n\
                 \x20 %sub_high_raw = add i32 %sub_low, {bn}\n\
                 \x20 %use_raw_hi = icmp slt i32 %sub_high_raw, %col_high_eff\n\
                 \x20 %sub_high = select i1 %use_raw_hi, i32 %sub_high_raw, i32 %col_high_eff\n"
            );
        } else {
            let _ = write!(
                out,
                "  %sub_off = mul i32 %j_sub, {bn}\n\
                 \x20 %sub_low = add i32 %col_low_ts, %sub_off\n\
                 \x20 %sub_high_raw = add i32 %sub_low, {bn}\n\
                 \x20 %use_raw_hi = icmp slt i32 %sub_high_raw, %col_high_ts\n\
                 \x20 %sub_high = select i1 %use_raw_hi, i32 %sub_high_raw, i32 %col_high_ts\n"
            );
        }
        let _ = write!(
            out,
            "  %has_cols = icmp slt i32 %sub_low, %sub_high\n\
             \x20 br i1 %has_cols, label %moe_active, label %exit_ret\n\n\
             moe_active:\n\
             \x20 %j_sup = sub i32 %sub_high, %sub_low\n\
             \x20 %tid_in_bn = icmp ult i32 %tid, %j_sup\n\
             \x20 br i1 %tid_in_bn, label %moe_load_id, label %moe_after_id\n\n\
             moe_load_id:\n\
             \x20 %id_gidx = add i32 %sub_low, %tid\n\
             \x20 %id_gidx64 = zext i32 %id_gidx to i64\n\
             \x20 %id_gp = getelementptr inbounds i32, ptr addrspace(1) %ids_dst_ptr, i64 %id_gidx64\n\
             \x20 %id_val = load i32, ptr addrspace(1) %id_gp, align 4\n\
             \x20 %id_lp = getelementptr inbounds i32, ptr addrspace(3) @{kname}.lds_ids, i32 %tid\n\
             \x20 store i32 %id_val, ptr addrspace(3) %id_lp, align 4\n\
             \x20 br label %moe_after_id\n\n\
             moe_after_id:\n\
             \x20 fence syncscope(\"workgroup\") release\n\
             \x20 call void @llvm.amdgcn.s.barrier()\n\
             \x20 fence syncscope(\"workgroup\") acquire\n\
             \x20 %row_base = mul i32 %bidx, {bm}\n\
             \x20 %col_base = add i32 %sub_low, 0\n\
             \x20 %cr_pos = icmp ugt i32 %channel_ratio, 0\n\
             \x20 %cr_safe = select i1 %cr_pos, i32 %channel_ratio, i32 1\n\
             \x20 %zx = udiv i32 %expert, %cr_safe\n\
             \x20 %zx64 = zext i32 %zx to i64\n\
             \x20 %srx64 = zext i32 %stride_row_x to i64\n\
             \x20 %scx64 = zext i32 %stride_channel_x to i64\n\
             \x20 %x_batch_blk = mul i64 %zx64, %scx64\n\
             \x20 %y_batch_i32 = add i64 0, 0\n\
             \x20 %scd64 = zext i32 %stride_col_dst to i64\n\
             \x20 %dst_batch = add i64 0, 0\n"
        );
    } else {
        let _ = write!(
            out,
            "entry:\n\
             \x20 %m_zero = icmp eq i32 %nrows_x, 0\n\
             \x20 %n_zero = icmp eq i32 %ncols_dst, 0\n\
             \x20 %empty_mn = or i1 %m_zero, %n_zero\n\
             \x20 br i1 %empty_mn, label %exit_ret, label %entry_ok\n\n\
             entry_ok:\n\
             \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
             \x20 %bidx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
             \x20 %bidy = call i32 @llvm.amdgcn.workgroup.id.y()\n\
             \x20 %bidz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
             \x20 %ntiles_m = and i32 %tile_mn_pack, 65535\n\
             \x20 %ntiles_n = lshr i32 %tile_mn_pack, 16\n\
             \x20 ; WGM=8 L2 XCC tile swizzle over linear tile index\n\
             \x20 %lidx_0 = mul i32 %bidy, %ntiles_m\n\
             \x20 %lidx = add i32 %lidx_0, %bidx\n\
             \x20 %grp_m8 = mul i32 %ntiles_n, 8\n\
             \x20 %grp_id = udiv i32 %lidx, %grp_m8\n\
             \x20 %first_m = shl i32 %grp_id, 3\n\
             \x20 %rem_m = sub i32 %ntiles_m, %first_m\n\
             \x20 %m_lt8 = icmp ult i32 %rem_m, 8\n\
             \x20 %grp_w = select i1 %m_lt8, i32 %rem_m, i32 8\n\
             \x20 %in_grp = urem i32 %lidx, %grp_m8\n\
             \x20 %tm_off = urem i32 %in_grp, %grp_w\n\
             \x20 %tm = add i32 %first_m, %tm_off\n\
             \x20 %tn = udiv i32 %in_grp, %grp_w\n\
             \x20 %row_base = mul i32 %tm, {bm}\n\
             \x20 %col_base = mul i32 %tn, {bn}\n"
        );
        let batch_z_var = if supports_split_k {
            out.push_str(
                "  %sk_hi = lshr i32 %glu_op, 16\n\
                 \x20 %sk_zero = icmp eq i32 %sk_hi, 0\n\
                 \x20 %split_k = select i1 %sk_zero, i32 1, i32 %sk_hi\n\
                 \x20 %sk_gt1 = icmp ugt i32 %split_k, 1\n\
                 \x20 %sk_id = urem i32 %bidz, %split_k\n\
                 \x20 %batch_z = udiv i32 %bidz, %split_k\n",
            );
            "%batch_z"
        } else {
            "%bidz"
        };
        if variant.is_few() {
            few_batch_z_var = Some(batch_z_var);
        }
        let _ = write!(
            out,
            "  %wt = udiv i32 {batch_z_var}, %nchannels_y\n\
             \x20 %zt = urem i32 {batch_z_var}, %nchannels_y\n\
             \x20 %wx = udiv i32 %wt, %sample_ratio\n\
             \x20 %zx = udiv i32 %zt, %channel_ratio\n\
             \x20 %wx64 = zext i32 %wx to i64\n\
             \x20 %zx64 = zext i32 %zx to i64\n\
             \x20 %srx64 = zext i32 %stride_row_x to i64\n\
             \x20 %scx64 = zext i32 %stride_channel_x to i64\n\
             \x20 %ssx64 = zext i32 %stride_sample_x to i64\n\
             \x20 %xo_w = mul i64 %wx64, %ssx64\n\
             \x20 %xo_z = mul i64 %zx64, %scx64\n\
             \x20 %x_batch_blk = add i64 %xo_w, %xo_z\n\
             \x20 %wt64 = zext i32 %wt to i64\n\
             \x20 %zt64 = zext i32 %zt to i64\n\
             \x20 %scy64 = zext i32 %stride_channel_y to i64\n\
             \x20 %ssy64 = zext i32 %stride_sample_y to i64\n\
             \x20 %yo_w = mul i64 %wt64, %ssy64\n\
             \x20 %yo_z = mul i64 %zt64, %scy64\n\
             \x20 %y_batch_i32_std = add i64 %yo_w, %yo_z\n\
             \x20 %scd64 = zext i32 %stride_col_dst to i64\n\
             \x20 %scdst64 = zext i32 %stride_channel_dst to i64\n\
             \x20 %ssdst64 = zext i32 %stride_sample_dst to i64\n\
             \x20 %do_w = mul i64 %wt64, %ssdst64\n\
             \x20 %do_z = mul i64 %zt64, %scdst64\n\
             \x20 %dst_batch = add i64 %do_w, %do_z\n"
        );
        if !variant.is_few() {
            out.push_str("  %y_batch_i32 = add i64 %y_batch_i32_std, 0\n");
        }
    }

    let kchunks_expr = match qtype {
        GgmlMmQuantType::Q4_0 | GgmlMmQuantType::Q4_1 | GgmlMmQuantType::Q8_0 | GgmlMmQuantType::Iq4Nl => {
            "  %nchunks = lshr i32 %k_blocks_x, 2\n"
        }
        GgmlMmQuantType::Q4K | GgmlMmQuantType::Q5K | GgmlMmQuantType::Q6K | GgmlMmQuantType::Iq4Xs => {
            "  %nchunks = shl i32 %k_blocks_x, 1\n"
        }
    };
    out.push_str(kchunks_expr);
    if variant.is_few() {
        out.push_str(
            "  %nunits = lshr i32 %nchunks, 1\n\
             \x20 %nunits64 = zext i32 %nunits to i64\n",
        );
        if variant == MmqTileVariant::FewIdT64x32Sb {
            out.push_str(
                "  %ncg64 = add i64 1, 0\n\
                 \x20 %y_bu = mul i64 %bidy64, %nunits64\n\
                 \x20 %y_batch_i32 = mul i64 %y_bu, 576\n",
            );
        } else {
            let bz = few_batch_z_var.unwrap_or("%bidz");
            let _ = write!(
                out,
                "  %ncg = lshr i32 %ncols_y, 3\n\
                 \x20 %ncg64 = zext i32 %ncg to i64\n\
                 \x20 %fbz64 = zext i32 {bz} to i64\n\
                 \x20 %y_bu0 = mul i64 %fbz64, %nunits64\n\
                 \x20 %y_bu1 = mul i64 %y_bu0, %ncg64\n\
                 \x20 %y_batch_i32 = mul i64 %y_bu1, 576\n"
            );
        }
    }

    // Wave / lane mapping (matches `tile.rs` exact hardware MFMA/WMMA operand layouts)
    match arch {
        MmqArch::CdnaMfma => {
            let wm_shift = if bm == 128 { 6 } else { 5 };
            let wn_shift = if bn == 64 { 5 } else { 4 };
            let _ = write!(
                out,
                "  %wave = lshr i32 %tid, 6\n\
                 \x20 %lane = and i32 %tid, 63\n\
                 \x20 %l16 = and i32 %lane, 15\n\
                 \x20 %lg = lshr i32 %lane, 4\n\
                 \x20 %lk_w = shl i32 %lg, 1\n\
                 \x20 %wa = and i32 %wave, 1\n\
                 \x20 %wm = shl i32 %wa, {wm_shift}\n\
                 \x20 %wb = lshr i32 %wave, 1\n\
                 \x20 %wn = shl i32 %wb, {wn_shift}\n"
            );
        }
        MmqArch::Gfx11Wmma | MmqArch::Gfx12Wmma => {
            let wm_shift = if bm == 128 { 5 } else { 4 };
            let wn_shift = if bn == 64 { 5 } else { 4 };
            let _ = write!(
                out,
                "  %wave = lshr i32 %tid, 5\n\
                 \x20 %lane = and i32 %tid, 31\n\
                 \x20 %l16 = and i32 %lane, 15\n\
                 \x20 %lg = lshr i32 %lane, 4\n\
                 \x20 %lk_w = shl i32 %lg, 1\n\
                 \x20 %wa = and i32 %wave, 3\n\
                 \x20 %wm = shl i32 %wa, {wm_shift}\n\
                 \x20 %wb = lshr i32 %wave, 2\n\
                 \x20 %wn = shl i32 %wb, {wn_shift}\n"
            );
        }
    }
    let _ = write!(
        out,
        "  %y_base_p = getelementptr inbounds i32, ptr addrspace(1) %y_ptr, i64 %y_batch_i32\n\
         \x20 %ncoly64 = zext i32 %ncols_y to i64\n\
         \x20 %row_tid_g = lshr i32 %tid, 2\n\
         \x20 %sub4 = and i32 %tid, 3\n"
    );

    let num_acc_sets = if variant.has_glu() { 2 } else { 1 };
    let k_end_var = if supports_split_k {
        "%kb_end"
    } else {
        "%nchunks"
    };
    let kb_init_var = if supports_split_k { "%kb_start" } else { "0" };

    let col_limit_var = if variant.is_moe() {
        "%sub_high"
    } else {
        "%ncols_dst"
    };
    let entry_zero_pred = if variant.is_moe() {
        "%moe_after_id"
    } else {
        "%entry_ok"
    };
    let (epi_zero_pred, epi_val_pred, epi_val_prefix) = if double_buf {
        let epi_zero = if supports_split_k {
            out.push_str(
                "  %sk_m1 = sub i32 %split_k, 1\n\
                 \x20 %nch_num = add i32 %nchunks, %sk_m1\n\
                 \x20 %sk_step = udiv i32 %nch_num, %split_k\n\
                 \x20 %kb_start = mul i32 %sk_id, %sk_step\n\
                 \x20 %kb_end_raw = add i32 %kb_start, %sk_step\n\
                 \x20 %kb_end_lt = icmp ult i32 %kb_end_raw, %nchunks\n\
                 \x20 %kb_end = select i1 %kb_end_lt, i32 %kb_end_raw, i32 %nchunks\n\
                 \x20 %has_k = icmp ult i32 %kb_start, %kb_end\n\
                 \x20 br i1 %has_k, label %kloop_pre, label %epi_or_exit\n\n\
                 epi_or_exit:\n\
                 \x20 br i1 %sk_gt1, label %exit_ret, label %epi\n\n\
                 kloop_pre:\n",
            );
            "%epi_or_exit"
        } else {
            out.push_str(
                "  %has_k = icmp ugt i32 %nchunks, 0\n\
                 \x20 br i1 %has_k, label %kloop_pre, label %epi\n\n\
                 kloop_pre:\n",
            );
            entry_zero_pred
        };
        // Prologue: prefetch first chunk (`kb_init_var`) and commit to stage `0`
        let yf_pre = emit_prefetch_y_tile(out, "pre", variant, kb_init_var, bn, col_limit_var);
        let xf_pre_up = emit_prefetch_x_tile(out, "pre_u", qtype, bm, "%x_ptr", kb_init_var);
        let xf_pre_gt = if variant.has_glu() {
            Some(emit_prefetch_x_tile(
                out,
                "pre_g",
                qtype,
                bm,
                "%x_gate_ptr",
                kb_init_var,
            ))
        } else {
            None
        };
        emit_store_y_tile(out, &kname, "pre_ys", variant, qtype, bn, "0", "0", &yf_pre);
        emit_store_x_tile(out, &kname, "pre_us", qtype, bm, "", "0", "0", "0", &xf_pre_up);
        if let Some(ref xf_gt) = xf_pre_gt {
            emit_store_x_tile(out, &kname, "pre_gs", qtype, bm, "_g", "0", "0", "0", xf_gt);
        }
        out.push_str(
            "  fence syncscope(\"workgroup\") release\n\
             \x20 call void @llvm.amdgcn.s.barrier()\n\
             \x20 fence syncscope(\"workgroup\") acquire\n\
             \x20 br label %kloop_pre_end\n\n\
             kloop_pre_end:\n\
             \x20 br label %kloop\n\n\
             kloop:\n",
        );
        let _ = writeln!(
            out,
            "  %kb = phi i32 [ {kb_init_var}, %kloop_pre_end ], [ %kb_next, %klatch_end ]\n\
             \x20 %stg_r = phi i1 [ false, %kloop_pre_end ], [ %stg_w, %klatch_end ]"
        );
        for sidx in 0..num_acc_sets {
            let p = if sidx == 0 { "up" } else { "gt" };
            for mi in 0..sub_m {
                for ni in 0..sub_n {
                    let _ = writeln!(
                        out,
                        "  %f_{p}_{mi}_{ni} = phi <{acc_lanes} x float> [ zeroinitializer, %kloop_pre_end ], [ %fn_{p}_{mi}_{ni}, %klatch_end ]"
                    );
                }
            }
        }
        let _ = write!(
            out,
            "  %r_a = select i1 %stg_r, i32 {lds_a_sz}, i32 0\n\
             \x20 %r_da = select i1 %stg_r, i32 {lds_da_sz}, i32 0\n\
             \x20 %r_ma = select i1 %stg_r, i32 {lds_ma_sz}, i32 0\n\
             \x20 %r_b = select i1 %stg_r, i32 {lds_b_sz}, i32 0\n\
             \x20 %r_db = select i1 %stg_r, i32 {lds_db_sz}, i32 0\n\
             \x20 %kb_next = add i32 %kb, 1\n\
             \x20 %has_next = icmp ult i32 %kb_next, {k_end_var}\n\
             \x20 %stg_w = xor i1 %stg_r, true\n\
             \x20 br i1 %has_next, label %kloop_pf, label %kloop_cmp\n\n\
             kloop_pf:\n"
        );
        let yf_pf = emit_prefetch_y_tile(out, "pf", variant, "%kb_next", bn, col_limit_var);
        let xf_pf_up = emit_prefetch_x_tile(out, "pf_u", qtype, bm, "%x_ptr", "%kb_next");
        let xf_pf_gt = if variant.has_glu() {
            Some(emit_prefetch_x_tile(
                out,
                "pf_g",
                qtype,
                bm,
                "%x_gate_ptr",
                "%kb_next",
            ))
        } else {
            None
        };
        out.push_str(
            "  br label %kloop_pf_end\n\n\
             kloop_pf_end:\n\
             \x20 br label %kloop_cmp\n\n\
             kloop_cmp:\n",
        );
        let yf_cmp = emit_y_prefetch_phis(out, "cmp_y", &yf_pf, "%kloop", "%kloop_pf_end");
        let xf_cmp_up = emit_x_prefetch_phis(out, "cmp_u", qtype, &xf_pf_up, "%kloop", "%kloop_pf_end");
        let xf_cmp_gt = xf_pf_gt.as_ref().map(|pf| {
            emit_x_prefetch_phis(out, "cmp_g", qtype, pf, "%kloop", "%kloop_pf_end")
        });

        let cur_f: Vec<Vec<String>> = (0..num_acc_sets)
            .map(|sidx| {
                let p = if sidx == 0 { "up" } else { "gt" };
                (0..sub_m)
                    .flat_map(|mi| (0..sub_n).map(move |ni| format!("%f_{p}_{mi}_{ni}")))
                    .collect()
            })
            .collect();
        let res_f = emit_cdna_compute_unrolled(
            out,
            &kname,
            variant,
            qtype,
            sub_m,
            sub_n,
            "%r_a",
            "%r_da",
            "%r_ma",
            "%r_b",
            "%r_db",
            &cur_f,
        );
        for (sidx, set_regs) in res_f.iter().enumerate().take(num_acc_sets) {
            let p = if sidx == 0 { "up" } else { "gt" };
            for mi in 0..sub_m {
                for ni in 0..sub_n {
                    let slot = (mi * sub_n + ni) as usize;
                    let _ = writeln!(
                        out,
                        "  %fn_{p}_{mi}_{ni} = bitcast <{acc_lanes} x float> {} to <{acc_lanes} x float>",
                        set_regs[slot]
                    );
                }
            }
        }
        out.push_str(
            "  br i1 %has_next, label %klatch, label %epi\n\n\
             klatch:\n",
        );
        let _ = write!(
            out,
            "  %w_a = select i1 %stg_w, i32 {lds_a_sz}, i32 0\n\
             \x20 %w_da = select i1 %stg_w, i32 {lds_da_sz}, i32 0\n\
             \x20 %w_ma = select i1 %stg_w, i32 {lds_ma_sz}, i32 0\n\
             \x20 %w_b = select i1 %stg_w, i32 {lds_b_sz}, i32 0\n\
             \x20 %w_db = select i1 %stg_w, i32 {lds_db_sz}, i32 0\n"
        );
        emit_store_y_tile(out, &kname, "pf_ys", variant, qtype, bn, "%w_db", "%w_b", &yf_cmp);
        emit_store_x_tile(
            out, &kname, "pf_us", qtype, bm, "", "%w_a", "%w_da", "%w_ma", &xf_cmp_up,
        );
        if let Some(ref xf_gt) = xf_cmp_gt {
            emit_store_x_tile(
                out, &kname, "pf_gs", qtype, bm, "_g", "%w_a", "%w_da", "%w_ma", xf_gt,
            );
        }
        out.push_str(
            "  fence syncscope(\"workgroup\") release\n\
             \x20 call void @llvm.amdgcn.s.barrier()\n\
             \x20 fence syncscope(\"workgroup\") acquire\n\
             \x20 br label %klatch_end\n\n\
             klatch_end:\n\
             \x20 br label %kloop\n\n\
             epi:\n",
        );
        (epi_zero, "%kloop_cmp", "%fn")
    } else {
        // Software-pipelined single-buffer K-loop: keeps 1x LDS footprint (2-4 WGs/CU on CDNA3)
        // while overlapping global prefetch of `kb+1` into VGPRs with `compute(kb)` from stage 0.
        let epi_zero = if supports_split_k {
            out.push_str(
                "  %sk_m1 = sub i32 %split_k, 1\n\
                 \x20 %nch_num = add i32 %nchunks, %sk_m1\n\
                 \x20 %sk_step = udiv i32 %nch_num, %split_k\n\
                 \x20 %kb_start = mul i32 %sk_id, %sk_step\n\
                 \x20 %kb_end_raw = add i32 %kb_start, %sk_step\n\
                 \x20 %kb_end_lt = icmp ult i32 %kb_end_raw, %nchunks\n\
                 \x20 %kb_end = select i1 %kb_end_lt, i32 %kb_end_raw, i32 %nchunks\n\
                 \x20 %has_k = icmp ult i32 %kb_start, %kb_end\n\
                 \x20 br i1 %has_k, label %kloop_pre, label %epi_or_exit\n\n\
                 epi_or_exit:\n\
                 \x20 br i1 %sk_gt1, label %exit_ret, label %epi\n\n\
                 kloop_pre:\n",
            );
            "%epi_or_exit"
        } else {
            out.push_str(
                "  %has_k = icmp ugt i32 %nchunks, 0\n\
                 \x20 br i1 %has_k, label %kloop_pre, label %epi\n\n\
                 kloop_pre:\n",
            );
            entry_zero_pred
        };
        // Prologue: prefetch first chunk (`kb_init_var`) into VGPRs and commit to stage `0`
        let yf = emit_prefetch_y_tile(out, "sb", variant, kb_init_var, bn, col_limit_var);
        let xf_up = emit_prefetch_x_tile(out, "sb_u", qtype, bm, "%x_ptr", kb_init_var);
        let xf_gt = if variant.has_glu() {
            Some(emit_prefetch_x_tile(
                out,
                "sb_g",
                qtype,
                bm,
                "%x_gate_ptr",
                kb_init_var,
            ))
        } else {
            None
        };
        emit_store_y_tile(out, &kname, "sb_ys", variant, qtype, bn, "0", "0", &yf);
        emit_store_x_tile(out, &kname, "sb_us", qtype, bm, "", "0", "0", "0", &xf_up);
        if let Some(ref xf_g) = xf_gt {
            emit_store_x_tile(out, &kname, "sb_gs", qtype, bm, "_g", "0", "0", "0", xf_g);
        }
        out.push_str(
            "  fence syncscope(\"workgroup\") release\n\
             \x20 call void @llvm.amdgcn.s.barrier()\n\
             \x20 fence syncscope(\"workgroup\") acquire\n\
             \x20 br label %kloop_pre_end\n\n\
             kloop_pre_end:\n\
             \x20 br label %kloop\n\n\
             kloop:\n",
        );
        let _ = writeln!(
            out,
            "  %kb = phi i32 [ {kb_init_var}, %kloop_pre_end ], [ %kb_next, %klatch_end ]"
        );
        for sidx in 0..num_acc_sets {
            let p = if sidx == 0 { "up" } else { "gt" };
            for mi in 0..sub_m {
                for ni in 0..sub_n {
                    let _ = writeln!(
                        out,
                        "  %f_{p}_{mi}_{ni} = phi <{acc_lanes} x float> [ zeroinitializer, %kloop_pre_end ], [ %fn_{p}_{mi}_{ni}, %klatch_end ]"
                    );
                }
            }
        }
        // Issue global prefetch for `kb_next` into VGPRs BEFORE computing `kb` from LDS stage `0`.
        let _ = write!(
            out,
            "  %kb_next = add i32 %kb, 1\n\
             \x20 %has_next = icmp ult i32 %kb_next, {k_end_var}\n\
             \x20 br i1 %has_next, label %kloop_pf, label %kloop_cmp\n\n\
             kloop_pf:\n"
        );
        let yf_pf = emit_prefetch_y_tile(out, "pf", variant, "%kb_next", bn, col_limit_var);
        let xf_pf_up = emit_prefetch_x_tile(out, "pf_u", qtype, bm, "%x_ptr", "%kb_next");
        let xf_pf_gt = if variant.has_glu() {
            Some(emit_prefetch_x_tile(
                out,
                "pf_g",
                qtype,
                bm,
                "%x_gate_ptr",
                "%kb_next",
            ))
        } else {
            None
        };
        out.push_str(
            "  br label %kloop_pf_end\n\n\
             kloop_pf_end:\n\
             \x20 br label %kloop_cmp\n\n\
             kloop_cmp:\n",
        );
        let yf_cmp = emit_y_prefetch_phis(out, "cmp_y", &yf_pf, "%kloop", "%kloop_pf_end");
        let xf_cmp_up = emit_x_prefetch_phis(out, "cmp_u", qtype, &xf_pf_up, "%kloop", "%kloop_pf_end");
        let xf_cmp_gt = xf_pf_gt.as_ref().map(|pf| {
            emit_x_prefetch_phis(out, "cmp_g", qtype, pf, "%kloop", "%kloop_pf_end")
        });

        let epi_val_pred = if unroll_ksub {
            let cur_f: Vec<Vec<String>> = (0..num_acc_sets)
                .map(|sidx| {
                    let p = if sidx == 0 { "up" } else { "gt" };
                    (0..sub_m)
                        .flat_map(|mi| (0..sub_n).map(move |ni| format!("%f_{p}_{mi}_{ni}")))
                        .collect()
                })
                .collect();
            let res_f = emit_cdna_compute_unrolled(
                out, &kname, variant, qtype, sub_m, sub_n, "0", "0", "0", "0", "0", &cur_f,
            );
            for (sidx, set_regs) in res_f.iter().enumerate().take(num_acc_sets) {
                let p = if sidx == 0 { "up" } else { "gt" };
                for mi in 0..sub_m {
                    for ni in 0..sub_n {
                        let slot = (mi * sub_n + ni) as usize;
                        let _ = writeln!(
                            out,
                            "  %fn_{p}_{mi}_{ni} = bitcast <{acc_lanes} x float> {} to <{acc_lanes} x float>",
                            set_regs[slot]
                        );
                    }
                }
            }
            "%kloop_cmp"
        } else {
            out.push_str(
                "  br label %ksub_pre\n\n\
                 ksub_pre:\n\
                 \x20 br label %ksub_loop\n\n\
                 ksub_loop:\n\
                 \x20 %ks = phi i32 [ 0, %ksub_pre ], [ %ks_next, %ksub_loop ]\n",
            );
            for sidx in 0..num_acc_sets {
                let p = if sidx == 0 { "up" } else { "gt" };
                for mi in 0..sub_m {
                    for ni in 0..sub_n {
                        let _ = writeln!(
                            out,
                            "  %kf_{p}_{mi}_{ni} = phi <{acc_lanes} x float> [ %f_{p}_{mi}_{ni}, %ksub_pre ], [ %kn_{p}_{mi}_{ni}, %ksub_loop ]"
                        );
                    }
                }
            }
            let _ = write!(
                out,
                "  %k_word_off = shl i32 %ks, 3\n\
                 \x20 %ks_bn = mul i32 %ks, {bn}\n\
                 \x20 %ks_bm = mul i32 %ks, {bm}\n"
            );
            if qtype == GgmlMmQuantType::Q6K {
                out.push_str("  %ks2_bm = shl i32 %ks_bm, 1\n");
            }
            let mut cur_f: Vec<Vec<String>> = (0..num_acc_sets)
                .map(|sidx| {
                    let p = if sidx == 0 { "up" } else { "gt" };
                    (0..sub_m)
                        .flat_map(|mi| (0..sub_n).map(move |ni| format!("%kf_{p}_{mi}_{ni}")))
                        .collect()
                })
                .collect();
            let mut dy_vals = Vec::with_capacity(sub_n as usize);
            let mut sy_vals = Vec::with_capacity(sub_n as usize);
            for ni in 0..sub_n {
                let ni16 = ni * 16;
                let _ = write!(
                    out,
                    "  %dy_c_{ni} = add i32 %wn, %l16\n\
                     \x20 %dy_co_{ni} = add i32 %dy_c_{ni}, %ks_bn\n\
                     \x20 %dy_i_{ni} = add i32 %dy_co_{ni}, {ni16}\n\
                     \x20 %dy_p_{ni} = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_db, i32 %dy_i_{ni}\n\
                     \x20 %dy_v_{ni} = load float, ptr addrspace(3) %dy_p_{ni}, align 4\n"
                );
                dy_vals.push(format!("%dy_v_{ni}"));
                if MmqTileVariant::y_uses_ds4(qtype) {
                    let _ = write!(
                        out,
                        "  %sy_p_{ni} = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_sb, i32 %dy_i_{ni}\n\
                         \x20 %sy_v_{ni} = load float, ptr addrspace(3) %sy_p_{ni}, align 4\n"
                    );
                    sy_vals.push(format!("%sy_v_{ni}"));
                }
            }
            let b_frags = emit_load_lds_b_frags(out, &kname, arch, sub_n, "0", "%k_word_off");
            for (sidx, acc_set) in cur_f.iter_mut().enumerate().take(num_acc_sets) {
                let tag = if sidx == 0 { "u" } else { "g" };
                let sfx = if sidx == 0 { "" } else { "_g" };
                let s_off_base = if qtype == GgmlMmQuantType::Q6K {
                    "%ks2_bm"
                } else {
                    "%ks_bm"
                };
                let next_f = emit_ksub_mma_and_scale(
                    out, &kname, sfx, tag, arch, qtype, bm, sub_m, sub_n, s_off_base,
                    "%k_word_off", &b_frags, &dy_vals, &sy_vals, acc_set,
                );
                *acc_set = next_f;
            }
            for (sidx, acc_set) in cur_f.iter().enumerate().take(num_acc_sets) {
                let p = if sidx == 0 { "up" } else { "gt" };
                for mi in 0..sub_m {
                    for ni in 0..sub_n {
                        let slot = (mi * sub_n + ni) as usize;
                        let _ = writeln!(
                            out,
                            "  %kn_{p}_{mi}_{ni} = bitcast <{acc_lanes} x float> {} to <{acc_lanes} x float>",
                            acc_set[slot]
                        );
                    }
                }
            }
            out.push_str(
                "  %ks_next = add i32 %ks, 1\n\
                 \x20 %ks_more = icmp ult i32 %ks_next, 4\n\
                 \x20 br i1 %ks_more, label %ksub_loop, label %ksub_done, !llvm.loop !1\n\n\
                 ksub_done:\n",
            );
            for sidx in 0..num_acc_sets {
                let p = if sidx == 0 { "up" } else { "gt" };
                for mi in 0..sub_m {
                    for ni in 0..sub_n {
                        let _ = writeln!(
                            out,
                            "  %fn_{p}_{mi}_{ni} = bitcast <{acc_lanes} x float> %kn_{p}_{mi}_{ni} to <{acc_lanes} x float>"
                        );
                    }
                }
            }
            "%ksub_done"
        };
        // On final iteration (`!has_next`), skip both barriers and LDS commit straight to `epi`.
        out.push_str(
            "  br i1 %has_next, label %klatch, label %epi\n\n\
             klatch:\n\
             \x20 fence syncscope(\"workgroup\") release\n\
             \x20 call void @llvm.amdgcn.s.barrier()\n\
             \x20 fence syncscope(\"workgroup\") acquire\n",
        );
        emit_store_y_tile(out, &kname, "pf_ys", variant, qtype, bn, "0", "0", &yf_cmp);
        emit_store_x_tile(
            out, &kname, "pf_us", qtype, bm, "", "0", "0", "0", &xf_cmp_up,
        );
        if let Some(ref xf_gt) = xf_cmp_gt {
            emit_store_x_tile(
                out, &kname, "pf_gs", qtype, bm, "_g", "0", "0", "0", xf_gt,
            );
        }
        out.push_str(
            "  fence syncscope(\"workgroup\") release\n\
             \x20 call void @llvm.amdgcn.s.barrier()\n\
             \x20 fence syncscope(\"workgroup\") acquire\n\
             \x20 br label %klatch_end\n\n\
             klatch_end:\n\
             \x20 br label %kloop\n\n\
             epi:\n",
        );
        (epi_zero, epi_val_pred, "%fn")
    };

    for sidx in 0..num_acc_sets {
        let p = if sidx == 0 { "up" } else { "gt" };
        for mi in 0..sub_m {
            for ni in 0..sub_n {
                let _ = writeln!(
                    out,
                    "  %fin_{p}_{mi}_{ni} = phi <{acc_lanes} x float> [ zeroinitializer, {epi_zero_pred} ], [ {epi_val_prefix}_{p}_{mi}_{ni}, {epi_val_pred} ]"
                );
            }
        }
    }

    emit_epilogue(
        out,
        &kname,
        arch,
        variant,
        sub_m,
        sub_n,
        acc_lanes,
        supports_split_k,
    );
}

struct YPrefetch {
    ys_raw: String,
    ys_li: String,
    ys_guard: bool,
    scatter_few: bool,
    yq: Vec<(String, String)>,
}

fn emit_prefetch_y_tile(
    out: &mut String,
    pfx: &str,
    variant: MmqTileVariant,
    kb_var: &str,
    bn: u32,
    col_limit_var: &str,
) -> YPrefetch {
    if variant.is_few() {
        return emit_prefetch_y_tile_few(out, pfx, kb_var, bn, col_limit_var);
    }
    let n_sc = bn * 4;
    let ys_guard = n_sc < GGML_MMQ_THREADS;
    let _ = write!(
        out,
        "  %{pfx}_ys_c = lshr i32 %tid, 2\n\
         \x20 %{pfx}_ys_s = and i32 %tid, 3\n\
         \x20 %{pfx}_ys_cg = add i32 %col_base, %{pfx}_ys_c\n\
         \x20 %{pfx}_ys_c_ok = icmp ult i32 %{pfx}_ys_cg, {col_limit_var}\n\
         \x20 %{pfx}_ys_li0 = mul i32 %{pfx}_ys_s, {bn}\n\
         \x20 %{pfx}_ys_li = add i32 %{pfx}_ys_li0, %{pfx}_ys_c\n"
    );
    if ys_guard {
        let _ = write!(
            out,
            "  %{pfx}_ys_in = icmp ult i32 %tid, {n_sc}\n\
             \x20 %{pfx}_ys_ok = and i1 %{pfx}_ys_in, %{pfx}_ys_c_ok\n"
        );
    } else {
        let _ = writeln!(out, "  %{pfx}_ys_ok = and i1 %{pfx}_ys_c_ok, true");
    }
    let _ = write!(
        out,
        "  %{pfx}_ys_cg_safe = select i1 %{pfx}_ys_ok, i32 %{pfx}_ys_cg, i32 0\n\
         \x20 %{pfx}_ys_s_safe = select i1 %{pfx}_ys_ok, i32 %{pfx}_ys_s, i32 0\n\
         \x20 %{pfx}_ys_kb64 = zext i32 {kb_var} to i64\n\
         \x20 %{pfx}_ys_koff = mul i64 %{pfx}_ys_kb64, %ncoly64\n\
         \x20 %{pfx}_ys_cg64 = zext i32 %{pfx}_ys_cg_safe to i64\n\
         \x20 %{pfx}_ys_blk = add i64 %{pfx}_ys_koff, %{pfx}_ys_cg64\n\
         \x20 %{pfx}_ys_blk36 = mul i64 %{pfx}_ys_blk, 36\n\
         \x20 %{pfx}_ys_s64 = zext i32 %{pfx}_ys_s_safe to i64\n\
         \x20 %{pfx}_ys_gi = add i64 %{pfx}_ys_blk36, %{pfx}_ys_s64\n\
         \x20 %{pfx}_ys_gp = getelementptr inbounds i32, ptr addrspace(1) %y_base_p, i64 %{pfx}_ys_gi\n\
         \x20 %{pfx}_ys_lv = load i32, ptr addrspace(1) %{pfx}_ys_gp, align 4\n\
         \x20 %{pfx}_ys_raw = select i1 %{pfx}_ys_ok, i32 %{pfx}_ys_lv, i32 0\n"
    );
    let passes = (bn * 8) / GGML_MMQ_THREADS;
    let mut yq = Vec::with_capacity(passes as usize);
    for p in 0..passes {
        let poff = p * GGML_MMQ_THREADS;
        let _ = write!(
            out,
            "  %{pfx}_yq_idx_{p} = add i32 %tid, {poff}\n\
             \x20 %{pfx}_yq_c_{p} = lshr i32 %{pfx}_yq_idx_{p}, 3\n\
             \x20 %{pfx}_yq_w4_{p} = and i32 %{pfx}_yq_idx_{p}, 7\n\
             \x20 %{pfx}_yq_w_{p} = shl i32 %{pfx}_yq_w4_{p}, 2\n\
             \x20 %{pfx}_yq_cg_{p} = add i32 %col_base, %{pfx}_yq_c_{p}\n\
             \x20 %{pfx}_yq_ok_{p} = icmp ult i32 %{pfx}_yq_cg_{p}, {col_limit_var}\n\
             \x20 %{pfx}_yq_cg_safe_{p} = select i1 %{pfx}_yq_ok_{p}, i32 %{pfx}_yq_cg_{p}, i32 0\n\
             \x20 %{pfx}_yq_c64_{p} = zext i32 %{pfx}_yq_cg_safe_{p} to i64\n\
             \x20 %{pfx}_yq_blk_{p} = add i64 %{pfx}_ys_koff, %{pfx}_yq_c64_{p}\n\
             \x20 %{pfx}_yq_b36_{p} = mul i64 %{pfx}_yq_blk_{p}, 36\n\
             \x20 %{pfx}_yq_woff_{p} = add i32 %{pfx}_yq_w_{p}, 4\n\
             \x20 %{pfx}_yq_w64_{p} = zext i32 %{pfx}_yq_woff_{p} to i64\n\
             \x20 %{pfx}_yq_gi_{p} = add i64 %{pfx}_yq_b36_{p}, %{pfx}_yq_w64_{p}\n\
             \x20 %{pfx}_yq_cs_{p} = mul i32 %{pfx}_yq_c_{p}, {LDS_ROW_STRIDE_I32}\n\
             \x20 %{pfx}_yq_li_{p} = add i32 %{pfx}_yq_cs_{p}, %{pfx}_yq_w_{p}\n\
             \x20 %{pfx}_yq_gp_{p} = getelementptr inbounds i32, ptr addrspace(1) %y_base_p, i64 %{pfx}_yq_gi_{p}\n\
             \x20 %{pfx}_yq_lv_{p} = load <4 x i32>, ptr addrspace(1) %{pfx}_yq_gp_{p}, align 4\n\
             \x20 %{pfx}_yq_v_{p} = select i1 %{pfx}_yq_ok_{p}, <4 x i32> %{pfx}_yq_lv_{p}, <4 x i32> zeroinitializer\n"
        );
        yq.push((format!("%{pfx}_yq_li_{p}"), format!("%{pfx}_yq_v_{p}")));
    }
    YPrefetch {
        ys_raw: format!("%{pfx}_ys_raw"),
        ys_li: format!("%{pfx}_ys_li"),
        ys_guard,
        scatter_few: false,
        yq,
    }
}

fn emit_prefetch_y_tile_few(
    out: &mut String,
    pfx: &str,
    kb_var: &str,
    bn: u32,
    col_limit_var: &str,
) -> YPrefetch {
    debug_assert_eq!(bn, 32);
    let _ = write!(
        out,
        "  %{pfx}_iu = lshr i32 {kb_var}, 1\n\
         \x20 %{pfx}_hu = and i32 {kb_var}, 1\n\
         \x20 %{pfx}_iu64 = zext i32 %{pfx}_iu to i64\n\
         \x20 %{pfx}_iu_ncg = mul i64 %{pfx}_iu64, %ncg64\n\
         \x20 %{pfx}_ys_col = lshr i32 %tid, 2\n\
         \x20 %{pfx}_ys_ks = and i32 %tid, 3\n\
         \x20 %{pfx}_ys_in = icmp ult i32 %tid, 128\n\
         \x20 %{pfx}_ys_c_ok = icmp ult i32 %{pfx}_ys_col, {col_limit_var}\n\
         \x20 %{pfx}_ys_ok = and i1 %{pfx}_ys_in, %{pfx}_ys_c_ok\n\
         \x20 %{pfx}_ys_li0 = mul i32 %{pfx}_ys_ks, {bn}\n\
         \x20 %{pfx}_ys_li = add i32 %{pfx}_ys_li0, %{pfx}_ys_col\n\
         \x20 %{pfx}_ys_hu4 = shl i32 %{pfx}_hu, 2\n\
         \x20 %{pfx}_ys_s = or i32 %{pfx}_ys_hu4, %{pfx}_ys_ks\n\
         \x20 %{pfx}_ys_cg = lshr i32 %{pfx}_ys_col, 3\n\
         \x20 %{pfx}_ys_g = and i32 %{pfx}_ys_col, 7\n\
         \x20 %{pfx}_ys_cg_s = select i1 %{pfx}_ys_ok, i32 %{pfx}_ys_cg, i32 0\n\
         \x20 %{pfx}_ys_g_s = select i1 %{pfx}_ys_ok, i32 %{pfx}_ys_g, i32 0\n\
         \x20 %{pfx}_ys_s_s = select i1 %{pfx}_ys_ok, i32 %{pfx}_ys_s, i32 0\n\
         \x20 %{pfx}_ys_cg64 = zext i32 %{pfx}_ys_cg_s to i64\n\
         \x20 %{pfx}_ys_fidx = add i64 %{pfx}_iu_ncg, %{pfx}_ys_cg64\n\
         \x20 %{pfx}_ys_fbase = mul i64 %{pfx}_ys_fidx, 576\n\
         \x20 %{pfx}_ys_gh = lshr i32 %{pfx}_ys_g_s, 1\n\
         \x20 %{pfx}_ys_gh16 = shl i32 %{pfx}_ys_gh, 4\n\
         \x20 %{pfx}_ys_s2 = shl i32 %{pfx}_ys_s_s, 1\n\
         \x20 %{pfx}_ys_go = and i32 %{pfx}_ys_g_s, 1\n\
         \x20 %{pfx}_ys_so0 = add i32 %{pfx}_ys_gh16, %{pfx}_ys_s2\n\
         \x20 %{pfx}_ys_so1 = add i32 %{pfx}_ys_so0, %{pfx}_ys_go\n\
         \x20 %{pfx}_ys_so = add i32 %{pfx}_ys_so1, 512\n\
         \x20 %{pfx}_ys_so64 = zext i32 %{pfx}_ys_so to i64\n\
         \x20 %{pfx}_ys_gi = add i64 %{pfx}_ys_fbase, %{pfx}_ys_so64\n\
         \x20 %{pfx}_ys_gp = getelementptr inbounds i32, ptr addrspace(1) %y_base_p, i64 %{pfx}_ys_gi\n\
         \x20 %{pfx}_ys_lv = load i32, ptr addrspace(1) %{pfx}_ys_gp, align 4\n\
         \x20 %{pfx}_ys_raw = select i1 %{pfx}_ys_ok, i32 %{pfx}_ys_lv, i32 0\n\
         \x20 %{pfx}_yq_col = lshr i32 %tid, 3\n\
         \x20 %{pfx}_yq_cg = lshr i32 %{pfx}_yq_col, 3\n\
         \x20 %{pfx}_yq_g = and i32 %{pfx}_yq_col, 7\n\
         \x20 %{pfx}_yq_ikl0 = lshr i32 %tid, 2\n\
         \x20 %{pfx}_yq_ikl = and i32 %{pfx}_yq_ikl0, 1\n\
         \x20 %{pfx}_yq_t4 = and i32 %tid, 3\n\
         \x20 %{pfx}_yq_hu2 = shl i32 %{pfx}_hu, 1\n\
         \x20 %{pfx}_yq_ik = or i32 %{pfx}_yq_hu2, %{pfx}_yq_ikl\n\
         \x20 %{pfx}_yq_ok = icmp ult i32 %{pfx}_yq_col, {col_limit_var}\n\
         \x20 %{pfx}_yq_cg_s = select i1 %{pfx}_yq_ok, i32 %{pfx}_yq_cg, i32 0\n\
         \x20 %{pfx}_yq_g_s = select i1 %{pfx}_yq_ok, i32 %{pfx}_yq_g, i32 0\n\
         \x20 %{pfx}_yq_ik_s = select i1 %{pfx}_yq_ok, i32 %{pfx}_yq_ik, i32 0\n\
         \x20 %{pfx}_yq_t4_s = select i1 %{pfx}_yq_ok, i32 %{pfx}_yq_t4, i32 0\n\
         \x20 %{pfx}_yq_cg64 = zext i32 %{pfx}_yq_cg_s to i64\n\
         \x20 %{pfx}_yq_fidx = add i64 %{pfx}_iu_ncg, %{pfx}_yq_cg64\n\
         \x20 %{pfx}_yq_fbase = mul i64 %{pfx}_yq_fidx, 576\n\
         \x20 %{pfx}_yq_ik128 = shl i32 %{pfx}_yq_ik_s, 7\n\
         \x20 %{pfx}_yq_g16 = shl i32 %{pfx}_yq_g_s, 4\n\
         \x20 %{pfx}_yq_t4_4 = shl i32 %{pfx}_yq_t4_s, 2\n\
         \x20 %{pfx}_yq_qo0 = add i32 %{pfx}_yq_ik128, %{pfx}_yq_g16\n\
         \x20 %{pfx}_yq_qo = add i32 %{pfx}_yq_qo0, %{pfx}_yq_t4_4\n\
         \x20 %{pfx}_yq_qo64 = zext i32 %{pfx}_yq_qo to i64\n\
         \x20 %{pfx}_yq_gi = add i64 %{pfx}_yq_fbase, %{pfx}_yq_qo64\n\
         \x20 %{pfx}_yq_gp = getelementptr inbounds i32, ptr addrspace(1) %y_base_p, i64 %{pfx}_yq_gi\n\
         \x20 %{pfx}_yq_lv = load <4 x i32>, ptr addrspace(1) %{pfx}_yq_gp, align 16\n\
         \x20 %{pfx}_yq_v = select i1 %{pfx}_yq_ok, <4 x i32> %{pfx}_yq_lv, <4 x i32> zeroinitializer\n\
         \x20 %{pfx}_yq_cs = mul i32 %{pfx}_yq_col, {LDS_ROW_STRIDE_I32}\n\
         \x20 %{pfx}_yq_ikl16 = shl i32 %{pfx}_yq_ikl, 4\n\
         \x20 %{pfx}_yq_li0 = add i32 %{pfx}_yq_cs, %{pfx}_yq_ikl16\n\
         \x20 %{pfx}_yq_li = add i32 %{pfx}_yq_li0, %{pfx}_yq_t4\n"
    );
    YPrefetch {
        ys_raw: format!("%{pfx}_ys_raw"),
        ys_li: format!("%{pfx}_ys_li"),
        ys_guard: true,
        scatter_few: true,
        yq: vec![(format!("%{pfx}_yq_li"), format!("%{pfx}_yq_v"))],
    }
}

fn emit_y_prefetch_phis(
    out: &mut String,
    pfx: &str,
    pf: &YPrefetch,
    pred_zero: &str,
    pred_pf: &str,
) -> YPrefetch {
    let _ = write!(
        out,
        "  %{pfx}_ys_raw = phi i32 [ 0, {pred_zero} ], [ {}, {pred_pf} ]\n\
         \x20 %{pfx}_ys_li = phi i32 [ 0, {pred_zero} ], [ {}, {pred_pf} ]\n",
        pf.ys_raw, pf.ys_li
    );
    let mut yq = Vec::with_capacity(pf.yq.len());
    for (i, (li, val)) in pf.yq.iter().enumerate() {
        let _ = write!(
            out,
            "  %{pfx}_yq_li_{i} = phi i32 [ 0, {pred_zero} ], [ {li}, {pred_pf} ]\n\
             \x20 %{pfx}_yq_v_{i} = phi <4 x i32> [ zeroinitializer, {pred_zero} ], [ {val}, {pred_pf} ]\n"
        );
        yq.push((format!("%{pfx}_yq_li_{i}"), format!("%{pfx}_yq_v_{i}")));
    }
    YPrefetch {
        ys_raw: format!("%{pfx}_ys_raw"),
        ys_li: format!("%{pfx}_ys_li"),
        ys_guard: pf.ys_guard,
        scatter_few: pf.scatter_few,
        yq,
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_store_y_tile(
    out: &mut String,
    kname: &str,
    pfx: &str,
    variant: MmqTileVariant,
    qtype: GgmlMmQuantType,
    bn: u32,
    db_off_var: &str,
    b_off_var: &str,
    yf: &YPrefetch,
) {
    let n_sc = bn * 4;
    if yf.ys_guard {
        let _ = write!(
            out,
            "  %{pfx}_yst_in = icmp ult i32 %tid, {n_sc}\n\
             \x20 br i1 %{pfx}_yst_in, label %{pfx}_yst_ok, label %{pfx}_yst_done\n\n\
             {pfx}_yst_ok:\n"
        );
    }
    let _ = writeln!(out, "  %{pfx}_ys_idx = add i32 {}, {db_off_var}", yf.ys_li);
    if variant.y_has_half2_ds4(qtype) {
        let _ = write!(
            out,
            "  %{pfx}_ys_lo16 = trunc i32 {} to i16\n\
             \x20 %{pfx}_ys_dh = bitcast i16 %{pfx}_ys_lo16 to half\n\
             \x20 %{pfx}_ys_df = fpext half %{pfx}_ys_dh to float\n\
             \x20 %{pfx}_ys_dp = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_db, i32 %{pfx}_ys_idx\n\
             \x20 store float %{pfx}_ys_df, ptr addrspace(3) %{pfx}_ys_dp, align 4\n",
            yf.ys_raw
        );
        if MmqTileVariant::y_uses_ds4(qtype) {
            let _ = write!(
                out,
                "  %{pfx}_ys_hi = lshr i32 {}, 16\n\
                 \x20 %{pfx}_ys_hi16 = trunc i32 %{pfx}_ys_hi to i16\n\
                 \x20 %{pfx}_ys_sh = bitcast i16 %{pfx}_ys_hi16 to half\n\
                 \x20 %{pfx}_ys_sf = fpext half %{pfx}_ys_sh to float\n\
                 \x20 %{pfx}_ys_sp = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_sb, i32 %{pfx}_ys_idx\n\
                 \x20 store float %{pfx}_ys_sf, ptr addrspace(3) %{pfx}_ys_sp, align 4\n",
                yf.ys_raw
            );
        }
    } else {
        let _ = write!(
            out,
            "  %{pfx}_ys_df = bitcast i32 {} to float\n\
             \x20 %{pfx}_ys_dp = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_db, i32 %{pfx}_ys_idx\n\
             \x20 store float %{pfx}_ys_df, ptr addrspace(3) %{pfx}_ys_dp, align 4\n",
            yf.ys_raw
        );
    }
    if yf.ys_guard {
        let _ = write!(out, "  br label %{pfx}_yst_done\n\n{pfx}_yst_done:\n");
    }
    if yf.scatter_few {
        for (i, (li, val)) in yf.yq.iter().enumerate() {
            let _ = writeln!(out, "  %{pfx}_yqb_{i} = add i32 {li}, {b_off_var}");
            for e in 0..4u32 {
                let off = e * 4;
                let _ = write!(
                    out,
                    "  %{pfx}_yqv_{i}_{e} = extractelement <4 x i32> {val}, i32 {e}\n\
                     \x20 %{pfx}_yqi_{i}_{e} = add i32 %{pfx}_yqb_{i}, {off}\n\
                     \x20 %{pfx}_yqp_{i}_{e} = getelementptr inbounds i32, ptr addrspace(3) @{kname}.lds_b, i32 %{pfx}_yqi_{i}_{e}\n\
                     \x20 store i32 %{pfx}_yqv_{i}_{e}, ptr addrspace(3) %{pfx}_yqp_{i}_{e}, align 4\n"
                );
            }
        }
    } else {
        for (i, (li, val)) in yf.yq.iter().enumerate() {
            let _ = write!(
                out,
                "  %{pfx}_yqi_{i} = add i32 {li}, {b_off_var}\n\
                 \x20 %{pfx}_yqp_{i} = getelementptr inbounds i32, ptr addrspace(3) @{kname}.lds_b, i32 %{pfx}_yqi_{i}\n\
                 \x20 store <4 x i32> {val}, ptr addrspace(3) %{pfx}_yqp_{i}, align 16\n"
            );
        }
    }
}

struct XPassPrefetch {
    rok: String,
    vec_vals: Vec<(String, &'static str)>, // (val_name, llvm_ty) for phi/unpack
    abase: String,
    da_i: String,
    da_i0: String,
    da_i1: String,
}

fn emit_prefetch_x_tile(
    out: &mut String,
    pfx: &str,
    qtype: GgmlMmQuantType,
    bm: u32,
    base_ptr: &str,
    kb_var: &str,
) -> Vec<XPassPrefetch> {
    let passes = bm / 64;
    let mut out_passes = Vec::with_capacity(passes as usize);
    for p in 0..passes {
        out_passes.push(emit_prefetch_x_pass(
            out, pfx, p, qtype, bm, base_ptr, kb_var,
        ));
    }
    out_passes
}

fn emit_prefetch_x_pass(
    out: &mut String,
    pfx: &str,
    p: u32,
    qtype: GgmlMmQuantType,
    bm: u32,
    base_ptr: &str,
    kb_var: &str,
) -> XPassPrefetch {
        let roff = p * 64;
        let t = format!("{pfx}_{p}");
        let _ = write!(
            out,
            "  %{t}_r = add i32 %row_tid_g, {roff}\n\
             \x20 %{t}_rg = add i32 %row_base, %{t}_r\n\
             \x20 %{t}_rok = icmp ult i32 %{t}_rg, %nrows_x\n\
             \x20 %{t}_rg_safe = select i1 %{t}_rok, i32 %{t}_rg, i32 0\n\
             \x20 %{t}_r64 = zext i32 %{t}_rg_safe to i64\n\
             \x20 %{t}_ro = mul i64 %{t}_r64, %srx64\n\
             \x20 %{t}_rblk = add i64 %x_batch_blk, %{t}_ro\n\
             \x20 %{t}_arow = mul i32 %{t}_r, {LDS_ROW_STRIDE_I32}\n\
             \x20 %{t}_sw8 = shl i32 %sub4, 3\n\
             \x20 %{t}_abase = add i32 %{t}_arow, %{t}_sw8\n\
             \x20 %{t}_da_idx = mul i32 %sub4, {bm}\n\
             \x20 %{t}_da_i = add i32 %{t}_da_idx, %{t}_r\n\
             \x20 %{t}_sub2 = shl i32 %sub4, 1\n\
             \x20 %{t}_da_idx0 = mul i32 %{t}_sub2, {bm}\n\
             \x20 %{t}_da_i0 = add i32 %{t}_da_idx0, %{t}_r\n\
             \x20 %{t}_da_i1 = add i32 %{t}_da_i0, {bm}\n"
        );
        let mut vec_vals: Vec<(String, &'static str)> = Vec::new();
        match qtype {
            GgmlMmQuantType::Q4_0 => {
                let _ = write!(
                    out,
                    "  %{t}_kb4 = shl i32 {kb_var}, 2\n\
                     \x20 %{t}_ksub = add i32 %{t}_kb4, %sub4\n\
                     \x20 %{t}_ksub64 = zext i32 %{t}_ksub to i64\n\
                     \x20 %{t}_gblk = add i64 %{t}_rblk, %{t}_ksub64\n\
                     \x20 %{t}_odd64 = and i64 %{t}_gblk, 1\n\
                     \x20 %{t}_is_odd = icmp ne i64 %{t}_odd64, 0\n\
                     \x20 %{t}_pair = lshr i64 %{t}_gblk, 1\n\
                     \x20 %{t}_pbyte = mul i64 %{t}_pair, 36\n\
                     \x20 %{t}_odd16 = shl i64 %{t}_odd64, 4\n\
                     \x20 %{t}_boff = add i64 %{t}_pbyte, %{t}_odd16\n\
                     \x20 %{t}_bp = getelementptr inbounds i8, ptr addrspace(1) {base_ptr}, i64 %{t}_boff\n\
                     \x20 %{t}_wv4 = load <4 x i32>, ptr addrspace(1) %{t}_bp, align 4\n\
                     \x20 %{t}_p4 = getelementptr inbounds i32, ptr addrspace(1) %{t}_bp, i64 4\n\
                     \x20 %{t}_w4 = load i32, ptr addrspace(1) %{t}_p4, align 4\n"
                );
                vec_vals.push((format!("%{t}_wv4"), "<4 x i32>"));
                vec_vals.push((format!("%{t}_w4"), "i32"));
                vec_vals.push((format!("%{t}_is_odd"), "i1"));
            }
            GgmlMmQuantType::Q4_1 => {
                let _ = write!(
                    out,
                    "  %{t}_kb4 = shl i32 {kb_var}, 2\n\
                     \x20 %{t}_ksub = add i32 %{t}_kb4, %sub4\n\
                     \x20 %{t}_ksub64 = zext i32 %{t}_ksub to i64\n\
                     \x20 %{t}_gblk = add i64 %{t}_rblk, %{t}_ksub64\n\
                     \x20 %{t}_boff = mul i64 %{t}_gblk, 20\n\
                     \x20 %{t}_bp = getelementptr inbounds i8, ptr addrspace(1) {base_ptr}, i64 %{t}_boff\n\
                     \x20 %{t}_dm = load i32, ptr addrspace(1) %{t}_bp, align 4\n\
                     \x20 %{t}_qp = getelementptr inbounds i32, ptr addrspace(1) %{t}_bp, i64 1\n\
                     \x20 %{t}_qv = load <4 x i32>, ptr addrspace(1) %{t}_qp, align 4\n"
                );
                vec_vals.push((format!("%{t}_dm"), "i32"));
                vec_vals.push((format!("%{t}_qv"), "<4 x i32>"));
            }
            GgmlMmQuantType::Q8_0 => {
                let _ = write!(
                    out,
                    "  %{t}_kb4 = shl i32 {kb_var}, 2\n\
                     \x20 %{t}_ksub = add i32 %{t}_kb4, %sub4\n\
                     \x20 %{t}_ksub64 = zext i32 %{t}_ksub to i64\n\
                     \x20 %{t}_gblk = add i64 %{t}_rblk, %{t}_ksub64\n\
                     \x20 %{t}_odd64 = and i64 %{t}_gblk, 1\n\
                     \x20 %{t}_is_odd = icmp ne i64 %{t}_odd64, 0\n\
                     \x20 %{t}_pair = lshr i64 %{t}_gblk, 1\n\
                     \x20 %{t}_pbyte = mul i64 %{t}_pair, 68\n\
                     \x20 %{t}_odd32 = shl i64 %{t}_odd64, 5\n\
                     \x20 %{t}_boff = add i64 %{t}_pbyte, %{t}_odd32\n\
                     \x20 %{t}_bp8 = getelementptr inbounds i8, ptr addrspace(1) {base_ptr}, i64 %{t}_boff\n\
                     \x20 %{t}_wv0 = load <4 x i32>, ptr addrspace(1) %{t}_bp8, align 4\n\
                     \x20 %{t}_p1 = getelementptr inbounds i32, ptr addrspace(1) %{t}_bp8, i64 4\n\
                     \x20 %{t}_wv1 = load <4 x i32>, ptr addrspace(1) %{t}_p1, align 4\n\
                     \x20 %{t}_p2 = getelementptr inbounds i32, ptr addrspace(1) %{t}_bp8, i64 8\n\
                     \x20 %{t}_w8 = load i32, ptr addrspace(1) %{t}_p2, align 4\n"
                );
                vec_vals.push((format!("%{t}_wv0"), "<4 x i32>"));
                vec_vals.push((format!("%{t}_wv1"), "<4 x i32>"));
                vec_vals.push((format!("%{t}_w8"), "i32"));
                vec_vals.push((format!("%{t}_is_odd"), "i1"));
            }
            GgmlMmQuantType::Q4K | GgmlMmQuantType::Q5K => {
                let is_q5k = qtype == GgmlMmQuantType::Q5K;
                let blk_bytes = if is_q5k { 176 } else { 144 };
                let qs_base = if is_q5k { 48 } else { 16 };
                let _ = write!(
                    out,
                    "  %{t}_sblk_k = lshr i32 {kb_var}, 1\n\
                     \x20 %{t}_khalf = and i32 {kb_var}, 1\n\
                     \x20 %{t}_ksub64 = zext i32 %{t}_sblk_k to i64\n\
                     \x20 %{t}_gblk = add i64 %{t}_rblk, %{t}_ksub64\n\
                     \x20 %{t}_boff = mul i64 %{t}_gblk, {blk_bytes}\n\
                     \x20 %{t}_bp = getelementptr inbounds i8, ptr addrspace(1) {base_ptr}, i64 %{t}_boff\n\
                     \x20 %{t}_hdr = load <4 x i32>, ptr addrspace(1) %{t}_bp, align 4\n\
                     \x20 %{t}_half4 = shl i32 %{t}_khalf, 2\n\
                     \x20 %{t}_sb_idx = add i32 %{t}_half4, %sub4\n\
                     \x20 %{t}_pair = lshr i32 %{t}_sb_idx, 1\n\
                     \x20 %{t}_pair32 = shl i32 %{t}_pair, 5\n\
                     \x20 %{t}_qoff32 = add i32 %{t}_pair32, {qs_base}\n\
                     \x20 %{t}_qoff = zext i32 %{t}_qoff32 to i64\n\
                     \x20 %{t}_qp0 = getelementptr inbounds i8, ptr addrspace(1) %{t}_bp, i64 %{t}_qoff\n\
                     \x20 %{t}_qv0 = load <4 x i32>, ptr addrspace(1) %{t}_qp0, align 4\n\
                     \x20 %{t}_qp1 = getelementptr inbounds i32, ptr addrspace(1) %{t}_qp0, i64 4\n\
                     \x20 %{t}_qv1 = load <4 x i32>, ptr addrspace(1) %{t}_qp1, align 4\n"
                );
                vec_vals.push((format!("%{t}_hdr"), "<4 x i32>"));
                vec_vals.push((format!("%{t}_qv0"), "<4 x i32>"));
                vec_vals.push((format!("%{t}_qv1"), "<4 x i32>"));
                vec_vals.push((format!("%{t}_khalf"), "i32"));
                if is_q5k {
                    let _ = write!(
                        out,
                        "  %{t}_qhp0 = getelementptr inbounds i8, ptr addrspace(1) %{t}_bp, i64 16\n\
                         \x20 %{t}_qhv0 = load <4 x i32>, ptr addrspace(1) %{t}_qhp0, align 4\n\
                         \x20 %{t}_qhp1 = getelementptr inbounds i8, ptr addrspace(1) %{t}_bp, i64 32\n\
                         \x20 %{t}_qhv1 = load <4 x i32>, ptr addrspace(1) %{t}_qhp1, align 4\n"
                    );
                    vec_vals.push((format!("%{t}_qhv0"), "<4 x i32>"));
                    vec_vals.push((format!("%{t}_qhv1"), "<4 x i32>"));
                }
            }
            GgmlMmQuantType::Q6K => {
                let _ = write!(
                    out,
                    "  %{t}_sblk_k = lshr i32 {kb_var}, 1\n\
                     \x20 %{t}_khalf = and i32 {kb_var}, 1\n\
                     \x20 %{t}_ksub64 = zext i32 %{t}_sblk_k to i64\n\
                     \x20 %{t}_gblk = add i64 %{t}_rblk, %{t}_ksub64\n\
                     \x20 %{t}_odd64 = and i64 %{t}_gblk, 1\n\
                     \x20 %{t}_is_odd = icmp ne i64 %{t}_odd64, 0\n\
                     \x20 %{t}_pair = lshr i64 %{t}_gblk, 1\n\
                     \x20 %{t}_pbyte = mul i64 %{t}_pair, 420\n\
                     \x20 %{t}_boff_raw = mul i64 %{t}_odd64, 210\n\
                     \x20 %{t}_sbase = add i64 %{t}_pbyte, %{t}_boff_raw\n\
                     \x20 %{t}_bptr = getelementptr inbounds i8, ptr addrspace(1) {base_ptr}, i64 %{t}_sbase\n\
                     \x20 %{t}_dptr = getelementptr inbounds i8, ptr addrspace(1) %{t}_bptr, i64 208\n\
                     \x20 %{t}_dh = load half, ptr addrspace(1) %{t}_dptr, align 2\n\
                     \x20 %{t}_kh8 = shl i32 %{t}_khalf, 3\n\
                     \x20 %{t}_g8_0 = add i32 %{t}_kh8, %{t}_sub2\n\
                     \x20 %{t}_scoff_0 = add i32 %{t}_g8_0, 192\n\
                     \x20 %{t}_scoff64 = zext i32 %{t}_scoff_0 to i64\n\
                     \x20 %{t}_scp = getelementptr inbounds i8, ptr addrspace(1) %{t}_bptr, i64 %{t}_scoff64\n\
                     \x20 %{t}_sc16 = load i16, ptr addrspace(1) %{t}_scp, align 2\n\
                     \x20 %{t}_kh64 = shl i32 %{t}_khalf, 6\n\
                     \x20 %{t}_qodd = and i32 %sub4, 1\n\
                     \x20 %{t}_qodd32 = shl i32 %{t}_qodd, 5\n\
                     \x20 %{t}_qloff32 = add i32 %{t}_kh64, %{t}_qodd32\n\
                     \x20 %{t}_qloff = zext i32 %{t}_qloff32 to i64\n\
                     \x20 %{t}_kh32 = shl i32 %{t}_khalf, 5\n\
                     \x20 %{t}_qhoff32 = add i32 %{t}_kh32, 128\n\
                     \x20 %{t}_qhoff = zext i32 %{t}_qhoff32 to i64\n"
                );
                for (tag, byte_off) in [("ql", format!("%{t}_qloff")), ("qh", format!("%{t}_qhoff"))] {
                    let _ = write!(
                        out,
                        "  %{t}_{tag}_abs = add i64 %{t}_sbase, {byte_off}\n\
                         \x20 %{t}_{tag}_al = and i64 %{t}_{tag}_abs, -4\n\
                         \x20 %{t}_{tag}_p0 = getelementptr inbounds i8, ptr addrspace(1) {base_ptr}, i64 %{t}_{tag}_al\n\
                         \x20 %{t}_{tag}_v0 = load <4 x i32>, ptr addrspace(1) %{t}_{tag}_p0, align 4\n\
                         \x20 %{t}_{tag}_p1 = getelementptr inbounds i32, ptr addrspace(1) %{t}_{tag}_p0, i64 4\n\
                         \x20 %{t}_{tag}_v1 = load <4 x i32>, ptr addrspace(1) %{t}_{tag}_p1, align 4\n\
                         \x20 %{t}_{tag}_p2 = getelementptr inbounds i32, ptr addrspace(1) %{t}_{tag}_p0, i64 8\n\
                         \x20 %{t}_{tag}_w8 = load i32, ptr addrspace(1) %{t}_{tag}_p2, align 4\n"
                    );
                }
                vec_vals.push((format!("%{t}_dh"), "half"));
                vec_vals.push((format!("%{t}_sc16"), "i16"));
                vec_vals.push((format!("%{t}_khalf"), "i32"));
                vec_vals.push((format!("%{t}_is_odd"), "i1"));
                vec_vals.push((format!("%{t}_ql_v0"), "<4 x i32>"));
                vec_vals.push((format!("%{t}_ql_v1"), "<4 x i32>"));
                vec_vals.push((format!("%{t}_ql_w8"), "i32"));
                vec_vals.push((format!("%{t}_qh_v0"), "<4 x i32>"));
                vec_vals.push((format!("%{t}_qh_v1"), "<4 x i32>"));
                vec_vals.push((format!("%{t}_qh_w8"), "i32"));
            }
            GgmlMmQuantType::Iq4Xs => {
                let _ = write!(
                    out,
                    "  %{t}_sblk_k = lshr i32 {kb_var}, 1\n\
                     \x20 %{t}_khalf = and i32 {kb_var}, 1\n\
                     \x20 %{t}_ksub64 = zext i32 %{t}_sblk_k to i64\n\
                     \x20 %{t}_gblk = add i64 %{t}_rblk, %{t}_ksub64\n\
                     \x20 %{t}_boff = mul i64 %{t}_gblk, 136\n\
                     \x20 %{t}_bp = getelementptr inbounds i8, ptr addrspace(1) {base_ptr}, i64 %{t}_boff\n\
                     \x20 %{t}_hdr = load <2 x i32>, ptr addrspace(1) %{t}_bp, align 4\n\
                     \x20 %{t}_half4 = shl i32 %{t}_khalf, 2\n\
                     \x20 %{t}_sb_idx = add i32 %{t}_half4, %sub4\n\
                     \x20 %{t}_sb16 = shl i32 %{t}_sb_idx, 4\n\
                     \x20 %{t}_qoff32 = add i32 %{t}_sb16, 8\n\
                     \x20 %{t}_qoff = zext i32 %{t}_qoff32 to i64\n\
                     \x20 %{t}_qp = getelementptr inbounds i8, ptr addrspace(1) %{t}_bp, i64 %{t}_qoff\n\
                     \x20 %{t}_qv = load <4 x i32>, ptr addrspace(1) %{t}_qp, align 4\n"
                );
                vec_vals.push((format!("%{t}_hdr"), "<2 x i32>"));
                vec_vals.push((format!("%{t}_qv"), "<4 x i32>"));
                vec_vals.push((format!("%{t}_sb_idx"), "i32"));
            }
            GgmlMmQuantType::Iq4Nl => unreachable!(),
        }
    XPassPrefetch {
        rok: format!("%{t}_rok"),
        vec_vals,
        abase: format!("%{t}_abase"),
        da_i: format!("%{t}_da_i"),
        da_i0: format!("%{t}_da_i0"),
        da_i1: format!("%{t}_da_i1"),
    }
}

fn emit_x_prefetch_phis(
    out: &mut String,
    pfx: &str,
    _qtype: GgmlMmQuantType,
    pf: &[XPassPrefetch],
    pred_zero: &str,
    pred_pf: &str,
) -> Vec<XPassPrefetch> {
    let mut out_passes = Vec::with_capacity(pf.len());
    for (p, item) in pf.iter().enumerate() {
        let t = format!("{pfx}_{p}");
        let _ = write!(
            out,
            "  %{t}_rok = phi i1 [ false, {pred_zero} ], [ {}, {pred_pf} ]\n\
             \x20 %{t}_abase = phi i32 [ 0, {pred_zero} ], [ {}, {pred_pf} ]\n\
             \x20 %{t}_da_i = phi i32 [ 0, {pred_zero} ], [ {}, {pred_pf} ]\n\
             \x20 %{t}_da_i0 = phi i32 [ 0, {pred_zero} ], [ {}, {pred_pf} ]\n\
             \x20 %{t}_da_i1 = phi i32 [ 0, {pred_zero} ], [ {}, {pred_pf} ]\n",
            item.rok, item.abase, item.da_i, item.da_i0, item.da_i1
        );
        let mut vec_vals = Vec::with_capacity(item.vec_vals.len());
        for (vi, (vname, ty)) in item.vec_vals.iter().enumerate() {
            let z = match *ty {
                "<4 x i32>" | "<2 x i32>" => "zeroinitializer",
                "half" => "0.0",
                "i1" => "false",
                _ => "0",
            };
            let _ = writeln!(
                out,
                "  %{t}_vv_{vi} = phi {ty} [ {z}, {pred_zero} ], [ {vname}, {pred_pf} ]"
            );
            vec_vals.push((format!("%{t}_vv_{vi}"), *ty));
        }
        out_passes.push(XPassPrefetch {
            rok: format!("%{t}_rok"),
            vec_vals,
            abase: format!("%{t}_abase"),
            da_i: format!("%{t}_da_i"),
            da_i0: format!("%{t}_da_i0"),
            da_i1: format!("%{t}_da_i1"),
        });
    }
    out_passes
}

#[allow(clippy::too_many_arguments)]
fn emit_store_x_tile(
    out: &mut String,
    kname: &str,
    pfx: &str,
    qtype: GgmlMmQuantType,
    _bm: u32,
    sfx: &str,
    a_off_var: &str,
    da_off_var: &str,
    ma_off_var: &str,
    xf: &[XPassPrefetch],
) {
    for (p, item) in xf.iter().enumerate() {
        let t = format!("{pfx}_{p}");
        let rok = &item.rok;
        let _ = writeln!(out, "  %{t}_ast = add i32 {}, {a_off_var}", item.abase);

        let emit_store_vec4_masked =
            |out: &mut String, word_off: u32, vals: [&str; 4]| {
                let _ = write!(
                    out,
                    "  %{t}_sv{word_off}_0 = insertelement <4 x i32> poison, i32 {}, i32 0\n\
                     \x20 %{t}_sv{word_off}_1 = insertelement <4 x i32> %{t}_sv{word_off}_0, i32 {}, i32 1\n\
                     \x20 %{t}_sv{word_off}_2 = insertelement <4 x i32> %{t}_sv{word_off}_1, i32 {}, i32 2\n\
                     \x20 %{t}_sv{word_off}_3 = insertelement <4 x i32> %{t}_sv{word_off}_2, i32 {}, i32 3\n\
                     \x20 %{t}_sv{word_off}_m = select i1 {rok}, <4 x i32> %{t}_sv{word_off}_3, <4 x i32> zeroinitializer\n\
                     \x20 %{t}_sai_{word_off} = add i32 %{t}_ast, {word_off}\n\
                     \x20 %{t}_sap_{word_off} = getelementptr inbounds i32, ptr addrspace(3) @{kname}.lds_a{sfx}, i32 %{t}_sai_{word_off}\n\
                     \x20 store <4 x i32> %{t}_sv{word_off}_m, ptr addrspace(3) %{t}_sap_{word_off}, align 16\n",
                    vals[0], vals[1], vals[2], vals[3]
                );
            };
        let emit_store_float_masked =
            |out: &mut String, base_idx: &str, arr_off: &str, val: &str, arr: &str, tag: &str| {
                let _ = write!(
                    out,
                    "  %{t}_st_{tag}_m = select i1 {rok}, float {val}, float 0.0\n\
                     \x20 %{t}_st_{tag}_i = add i32 {base_idx}, {arr_off}\n\
                     \x20 %{t}_st_{tag}_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.{arr}{sfx}, i32 %{t}_st_{tag}_i\n\
                     \x20 store float %{t}_st_{tag}_m, ptr addrspace(3) %{t}_st_{tag}_p, align 4\n"
                );
            };

        match qtype {
            GgmlMmQuantType::Q4_0 => {
                let wv4 = &item.vec_vals[0].0;
                let w4 = &item.vec_vals[1].0;
                let is_odd = &item.vec_vals[2].0;
                let _ = write!(
                    out,
                    "  %{t}_w0 = extractelement <4 x i32> {wv4}, i32 0\n\
                     \x20 %{t}_w1 = extractelement <4 x i32> {wv4}, i32 1\n\
                     \x20 %{t}_w2 = extractelement <4 x i32> {wv4}, i32 2\n\
                     \x20 %{t}_w3 = extractelement <4 x i32> {wv4}, i32 3\n\
                     \x20 %{t}_dhi = lshr i32 %{t}_w0, 16\n\
                     \x20 %{t}_du = select i1 {is_odd}, i32 %{t}_dhi, i32 %{t}_w0\n\
                     \x20 %{t}_d16 = trunc i32 %{t}_du to i16\n\
                     \x20 %{t}_dh = bitcast i16 %{t}_d16 to half\n\
                     \x20 %{t}_df = fpext half %{t}_dh to float\n\
                     \x20 %{t}_s0 = call i32 @llvm.fshl.i32(i32 %{t}_w1, i32 %{t}_w0, i32 16)\n\
                     \x20 %{t}_s1 = call i32 @llvm.fshl.i32(i32 %{t}_w2, i32 %{t}_w1, i32 16)\n\
                     \x20 %{t}_s2 = call i32 @llvm.fshl.i32(i32 %{t}_w3, i32 %{t}_w2, i32 16)\n\
                     \x20 %{t}_s3 = call i32 @llvm.fshl.i32(i32 {w4}, i32 %{t}_w3, i32 16)\n\
                     \x20 %{t}_q0 = select i1 {is_odd}, i32 %{t}_w1, i32 %{t}_s0\n\
                     \x20 %{t}_q1 = select i1 {is_odd}, i32 %{t}_w2, i32 %{t}_s1\n\
                     \x20 %{t}_q2 = select i1 {is_odd}, i32 %{t}_w3, i32 %{t}_s2\n\
                     \x20 %{t}_q3 = select i1 {is_odd}, i32 {w4}, i32 %{t}_s3\n"
                );
                for i in 0..4u32 {
                    let _ = write!(
                        out,
                        "  %{t}_lo{i}_u = and i32 %{t}_q{i}, 252645135\n\
                         \x20 %{t}_lo{i}_a = add i32 %{t}_lo{i}_u, 2021161080\n\
                         \x20 %{t}_lo{i} = xor i32 %{t}_lo{i}_a, -2139062144\n\
                         \x20 %{t}_sh{i} = lshr i32 %{t}_q{i}, 4\n\
                         \x20 %{t}_hi{i}_u = and i32 %{t}_sh{i}, 252645135\n\
                         \x20 %{t}_hi{i}_a = add i32 %{t}_hi{i}_u, 2021161080\n\
                         \x20 %{t}_hi{i} = xor i32 %{t}_hi{i}_a, -2139062144\n"
                    );
                }
                emit_store_vec4_masked(
                    out,
                    0,
                    [
                        &format!("%{t}_lo0"),
                        &format!("%{t}_lo1"),
                        &format!("%{t}_lo2"),
                        &format!("%{t}_lo3"),
                    ],
                );
                emit_store_vec4_masked(
                    out,
                    4,
                    [
                        &format!("%{t}_hi0"),
                        &format!("%{t}_hi1"),
                        &format!("%{t}_hi2"),
                        &format!("%{t}_hi3"),
                    ],
                );
                emit_store_float_masked(out, &item.da_i, da_off_var, &format!("%{t}_df"), "lds_da", "da");
            }
            GgmlMmQuantType::Q4_1 => {
                let dm = &item.vec_vals[0].0;
                let qv = &item.vec_vals[1].0;
                let _ = write!(
                    out,
                    "  %{t}_d16 = trunc i32 {dm} to i16\n\
                     \x20 %{t}_dh = bitcast i16 %{t}_d16 to half\n\
                     \x20 %{t}_df = fpext half %{t}_dh to float\n\
                     \x20 %{t}_mhi = lshr i32 {dm}, 16\n\
                     \x20 %{t}_m16 = trunc i32 %{t}_mhi to i16\n\
                     \x20 %{t}_mh = bitcast i16 %{t}_m16 to half\n\
                     \x20 %{t}_mf = fpext half %{t}_mh to float\n"
                );
                for i in 0..4u32 {
                    let _ = write!(
                        out,
                        "  %{t}_q{i} = extractelement <4 x i32> {qv}, i32 {i}\n\
                         \x20 %{t}_lo{i} = and i32 %{t}_q{i}, 252645135\n\
                         \x20 %{t}_sh{i} = lshr i32 %{t}_q{i}, 4\n\
                         \x20 %{t}_hi{i} = and i32 %{t}_sh{i}, 252645135\n"
                    );
                }
                emit_store_vec4_masked(
                    out,
                    0,
                    [
                        &format!("%{t}_lo0"),
                        &format!("%{t}_lo1"),
                        &format!("%{t}_lo2"),
                        &format!("%{t}_lo3"),
                    ],
                );
                emit_store_vec4_masked(
                    out,
                    4,
                    [
                        &format!("%{t}_hi0"),
                        &format!("%{t}_hi1"),
                        &format!("%{t}_hi2"),
                        &format!("%{t}_hi3"),
                    ],
                );
                emit_store_float_masked(out, &item.da_i, da_off_var, &format!("%{t}_df"), "lds_da", "da");
                emit_store_float_masked(out, &item.da_i, ma_off_var, &format!("%{t}_mf"), "lds_ma", "ma");
            }
            GgmlMmQuantType::Q8_0 => {
                let wv0 = &item.vec_vals[0].0;
                let wv1 = &item.vec_vals[1].0;
                let w8 = &item.vec_vals[2].0;
                let is_odd = &item.vec_vals[3].0;
                for i in 0..4u32 {
                    let _ = writeln!(out, "  %{t}_w{i} = extractelement <4 x i32> {wv0}, i32 {i}");
                }
                for i in 0..4u32 {
                    let _ = writeln!(
                        out,
                        "  %{t}_w{} = extractelement <4 x i32> {wv1}, i32 {i}",
                        i + 4
                    );
                }
                let _ = write!(
                    out,
                    "  %{t}_w8 = add i32 {w8}, 0\n\
                     \x20 %{t}_dhi = lshr i32 %{t}_w0, 16\n\
                     \x20 %{t}_du = select i1 {is_odd}, i32 %{t}_dhi, i32 %{t}_w0\n\
                     \x20 %{t}_d16 = trunc i32 %{t}_du to i16\n\
                     \x20 %{t}_dh = bitcast i16 %{t}_d16 to half\n\
                     \x20 %{t}_df = fpext half %{t}_dh to float\n"
                );
                for i in 0..8u32 {
                    let next_w = i + 1;
                    let _ = write!(
                        out,
                        "  %{t}_s{i} = call i32 @llvm.fshl.i32(i32 %{t}_w{next_w}, i32 %{t}_w{i}, i32 16)\n\
                         \x20 %{t}_q{i} = select i1 {is_odd}, i32 %{t}_w{next_w}, i32 %{t}_s{i}\n"
                    );
                }
                emit_store_vec4_masked(
                    out,
                    0,
                    [
                        &format!("%{t}_q0"),
                        &format!("%{t}_q1"),
                        &format!("%{t}_q2"),
                        &format!("%{t}_q3"),
                    ],
                );
                emit_store_vec4_masked(
                    out,
                    4,
                    [
                        &format!("%{t}_q4"),
                        &format!("%{t}_q5"),
                        &format!("%{t}_q6"),
                        &format!("%{t}_q7"),
                    ],
                );
                emit_store_float_masked(out, &item.da_i, da_off_var, &format!("%{t}_df"), "lds_da", "da");
            }
            GgmlMmQuantType::Q4K | GgmlMmQuantType::Q5K => {
                let is_q5k = qtype == GgmlMmQuantType::Q5K;
                let hdr = &item.vec_vals[0].0;
                let qv0 = &item.vec_vals[1].0;
                let qv1 = &item.vec_vals[2].0;
                let khalf = &item.vec_vals[3].0;
                let _ = write!(
                    out,
                    "  %{t}_ddm = extractelement <4 x i32> {hdr}, i32 0\n\
                     \x20 %{t}_d16 = trunc i32 %{t}_ddm to i16\n\
                     \x20 %{t}_dh = bitcast i16 %{t}_d16 to half\n\
                     \x20 %{t}_df = fpext half %{t}_dh to float\n\
                     \x20 %{t}_dmhi = lshr i32 %{t}_ddm, 16\n\
                     \x20 %{t}_dm16 = trunc i32 %{t}_dmhi to i16\n\
                     \x20 %{t}_dmh = bitcast i16 %{t}_dm16 to half\n\
                     \x20 %{t}_dmf = fpext half %{t}_dmh to float\n\
                     \x20 %{t}_half4 = shl i32 {khalf}, 2\n\
                     \x20 %{t}_sb_idx = add i32 %{t}_half4, %sub4\n\
                     \x20 %{t}_scw1 = extractelement <4 x i32> {hdr}, i32 1\n\
                     \x20 %{t}_scw2 = extractelement <4 x i32> {hdr}, i32 2\n\
                     \x20 %{t}_scw3 = extractelement <4 x i32> {hdr}, i32 3\n\
                     \x20 %{t}_kh_nz = icmp ne i32 {khalf}, 0\n\
                     \x20 %{t}_sub8 = shl i32 %sub4, 3\n\
                     \x20 %{t}_bs0_lo = lshr i32 %{t}_scw1, %{t}_sub8\n\
                     \x20 %{t}_bsp4_lo = lshr i32 %{t}_scw2, %{t}_sub8\n\
                     \x20 %{t}_sc_lo_raw = and i32 %{t}_bs0_lo, 63\n\
                     \x20 %{t}_mn_lo_raw = and i32 %{t}_bsp4_lo, 63\n\
                     \x20 %{t}_b_s0_hi_byte = lshr i32 %{t}_scw1, %{t}_sub8\n\
                     \x20 %{t}_b_sp4_hi_byte = lshr i32 %{t}_scw2, %{t}_sub8\n\
                     \x20 %{t}_b_sm4_hi_byte = lshr i32 %{t}_scw3, %{t}_sub8\n\
                     \x20 %{t}_hi_ln = and i32 %{t}_b_sm4_hi_byte, 15\n\
                     \x20 %{t}_hi_hn_0 = and i32 %{t}_b_sm4_hi_byte, 240\n\
                     \x20 %{t}_hi_hn = lshr i32 %{t}_hi_hn_0, 4\n\
                     \x20 %{t}_s0_top_0 = lshr i32 %{t}_b_s0_hi_byte, 6\n\
                     \x20 %{t}_s0_top = and i32 %{t}_s0_top_0, 3\n\
                     \x20 %{t}_s0_sh = shl i32 %{t}_s0_top, 4\n\
                     \x20 %{t}_sp4_top_0 = lshr i32 %{t}_b_sp4_hi_byte, 6\n\
                     \x20 %{t}_sp4_top = and i32 %{t}_sp4_top_0, 3\n\
                     \x20 %{t}_sp4_sh = shl i32 %{t}_sp4_top, 4\n\
                     \x20 %{t}_sc_hi_raw = or i32 %{t}_hi_ln, %{t}_s0_sh\n\
                     \x20 %{t}_mn_hi_raw = or i32 %{t}_hi_hn, %{t}_sp4_sh\n\
                     \x20 %{t}_sc_i = select i1 %{t}_kh_nz, i32 %{t}_sc_hi_raw, i32 %{t}_sc_lo_raw\n\
                     \x20 %{t}_mn_i = select i1 %{t}_kh_nz, i32 %{t}_mn_hi_raw, i32 %{t}_mn_lo_raw\n\
                     \x20 %{t}_sc_f = uitofp i32 %{t}_sc_i to float\n\
                     \x20 %{t}_mn_f = uitofp i32 %{t}_mn_i to float\n\
                     \x20 %{t}_sc_scaled = fmul float %{t}_df, %{t}_sc_f\n\
                     \x20 %{t}_mn_scaled = fmul float %{t}_dmf, %{t}_mn_f\n\
                     \x20 %{t}_hinib = and i32 %{t}_sb_idx, 1\n\
                     \x20 %{t}_nsh = shl i32 %{t}_hinib, 2\n"
                );
                for i in 0..8u32 {
                    let (vec_s, elem) = if i < 4 { (qv0, i) } else { (qv1, i - 4) };
                    let _ = write!(
                        out,
                        "  %{t}_qw{i} = extractelement <4 x i32> {vec_s}, i32 {elem}\n\
                         \x20 %{t}_qsh{i} = lshr i32 %{t}_qw{i}, %{t}_nsh\n\
                         \x20 %{t}_ql4_{i} = and i32 %{t}_qsh{i}, 252645135\n"
                    );
                    if is_q5k {
                        let qhv = if i < 4 { &item.vec_vals[4].0 } else { &item.vec_vals[5].0 };
                        let _ = write!(
                            out,
                            "  %{t}_qhw{i} = extractelement <4 x i32> {qhv}, i32 {elem}\n\
                             \x20 %{t}_qhs{i} = lshr i32 %{t}_qhw{i}, %{t}_sb_idx\n\
                             \x20 %{t}_qhm{i} = and i32 %{t}_qhs{i}, 16843009\n\
                             \x20 %{t}_qhb{i} = shl i32 %{t}_qhm{i}, 4\n\
                             \x20 %{t}_qu{i} = or i32 %{t}_ql4_{i}, %{t}_qhb{i}\n"
                        );
                    } else {
                        let _ = writeln!(out, "  %{t}_qu{i} = add i32 %{t}_ql4_{i}, 0");
                    }
                }
                emit_store_vec4_masked(
                    out,
                    0,
                    [
                        &format!("%{t}_qu0"),
                        &format!("%{t}_qu1"),
                        &format!("%{t}_qu2"),
                        &format!("%{t}_qu3"),
                    ],
                );
                emit_store_vec4_masked(
                    out,
                    4,
                    [
                        &format!("%{t}_qu4"),
                        &format!("%{t}_qu5"),
                        &format!("%{t}_qu6"),
                        &format!("%{t}_qu7"),
                    ],
                );
                emit_store_float_masked(
                    out,
                    &item.da_i,
                    da_off_var,
                    &format!("%{t}_sc_scaled"),
                    "lds_da",
                    "da",
                );
                emit_store_float_masked(
                    out,
                    &item.da_i,
                    ma_off_var,
                    &format!("%{t}_mn_scaled"),
                    "lds_ma",
                    "ma",
                );
            }
            GgmlMmQuantType::Q6K => {
                let dh = &item.vec_vals[0].0;
                let sc16 = &item.vec_vals[1].0;
                let _khalf = &item.vec_vals[2].0;
                let is_odd = &item.vec_vals[3].0;
                let ql_v0 = &item.vec_vals[4].0;
                let ql_v1 = &item.vec_vals[5].0;
                let ql_w8 = &item.vec_vals[6].0;
                let qh_v0 = &item.vec_vals[7].0;
                let qh_v1 = &item.vec_vals[8].0;
                let qh_w8 = &item.vec_vals[9].0;
                let _ = write!(
                    out,
                    "  %{t}_df = fpext half {dh} to float\n\
                     \x20 %{t}_sc32 = zext i16 {sc16} to i32\n\
                     \x20 %{t}_sc0_b = trunc i32 %{t}_sc32 to i8\n\
                     \x20 %{t}_sc1_s = lshr i32 %{t}_sc32, 8\n\
                     \x20 %{t}_sc1_b = trunc i32 %{t}_sc1_s to i8\n\
                     \x20 %{t}_sc0_f = sitofp i8 %{t}_sc0_b to float\n\
                     \x20 %{t}_sc1_f = sitofp i8 %{t}_sc1_b to float\n\
                     \x20 %{t}_dsc0 = fmul float %{t}_df, %{t}_sc0_f\n\
                     \x20 %{t}_dsc1 = fmul float %{t}_df, %{t}_sc1_f\n\
                     \x20 %{t}_ql_sh0 = lshr i32 %sub4, 1\n\
                     \x20 %{t}_ql_sh = shl i32 %{t}_ql_sh0, 2\n\
                     \x20 %{t}_qh_sh = shl i32 %sub4, 1\n"
                );
                emit_store_float_masked(
                    out,
                    &item.da_i0,
                    da_off_var,
                    &format!("%{t}_dsc0"),
                    "lds_da",
                    "d0",
                );
                emit_store_float_masked(
                    out,
                    &item.da_i1,
                    da_off_var,
                    &format!("%{t}_dsc1"),
                    "lds_da",
                    "d1",
                );
                for (tag, v0, v1, w8) in [("ql", ql_v0, ql_v1, ql_w8), ("qh", qh_v0, qh_v1, qh_w8)] {
                    for i in 0..8u32 {
                        let (vec_s, elem) = if i < 4 { (v0, i) } else { (v1, i - 4) };
                        let _ = writeln!(
                            out,
                            "  %{t}_{tag}_raw{i} = extractelement <4 x i32> {vec_s}, i32 {elem}"
                        );
                    }
                    for i in 0..8u32 {
                        let next_ref = if i == 7 {
                            w8.to_owned()
                        } else {
                            format!("%{t}_{tag}_raw{}", i + 1)
                        };
                        let _ = write!(
                            out,
                            "  %{t}_{tag}_fsh{i} = call i32 @llvm.fshl.i32(i32 {next_ref}, i32 %{t}_{tag}_raw{i}, i32 16)\n\
                             \x20 %{t}_{tag}_w{i} = select i1 {is_odd}, i32 %{t}_{tag}_fsh{i}, i32 %{t}_{tag}_raw{i}\n"
                        );
                    }
                }
                for i in 0..8u32 {
                    let _ = write!(
                        out,
                        "  %{t}_qls{i} = lshr i32 %{t}_ql_w{i}, %{t}_ql_sh\n\
                         \x20 %{t}_ql4_{i} = and i32 %{t}_qls{i}, 252645135\n\
                         \x20 %{t}_qhs{i} = lshr i32 %{t}_qh_w{i}, %{t}_qh_sh\n\
                         \x20 %{t}_qh2_{i} = and i32 %{t}_qhs{i}, 50529027\n\
                         \x20 %{t}_qh4_{i} = shl i32 %{t}_qh2_{i}, 4\n\
                         \x20 %{t}_qu{i} = or i32 %{t}_ql4_{i}, %{t}_qh4_{i}\n\
                         \x20 %{t}_qa{i} = add i32 %{t}_qu{i}, 1616928864\n\
                         \x20 %{t}_qs{i} = xor i32 %{t}_qa{i}, -2139062144\n"
                    );
                }
                emit_store_vec4_masked(
                    out,
                    0,
                    [
                        &format!("%{t}_qs0"),
                        &format!("%{t}_qs1"),
                        &format!("%{t}_qs2"),
                        &format!("%{t}_qs3"),
                    ],
                );
                emit_store_vec4_masked(
                    out,
                    4,
                    [
                        &format!("%{t}_qs4"),
                        &format!("%{t}_qs5"),
                        &format!("%{t}_qs6"),
                        &format!("%{t}_qs7"),
                    ],
                );
            }
            GgmlMmQuantType::Iq4Xs => {
                let t0 = i32::from_le_bytes([-127i8 as u8, -104i8 as u8, -83i8 as u8, -65i8 as u8]);
                let t1 = i32::from_le_bytes([-49i8 as u8, -35i8 as u8, -22i8 as u8, -10i8 as u8]);
                let t2 = i32::from_le_bytes([1u8, 13, 25, 38]);
                let t3 = i32::from_le_bytes([53u8, 69, 89, 113]);
                let hdr = &item.vec_vals[0].0;
                let qv = &item.vec_vals[1].0;
                let sb_idx = &item.vec_vals[2].0;
                let _ = write!(
                    out,
                    "  %{t}_dsh = extractelement <2 x i32> {hdr}, i32 0\n\
                     \x20 %{t}_slw = extractelement <2 x i32> {hdr}, i32 1\n\
                     \x20 %{t}_d16 = trunc i32 %{t}_dsh to i16\n\
                     \x20 %{t}_dh = bitcast i16 %{t}_d16 to half\n\
                     \x20 %{t}_df = fpext half %{t}_dh to float\n\
                     \x20 %{t}_sch = lshr i32 %{t}_dsh, 16\n\
                     \x20 %{t}_sb4 = shl i32 {sb_idx}, 2\n\
                     \x20 %{t}_sh_sh = shl i32 {sb_idx}, 1\n\
                     \x20 %{t}_sls = lshr i32 %{t}_slw, %{t}_sb4\n\
                     \x20 %{t}_lslo = and i32 %{t}_sls, 15\n\
                     \x20 %{t}_shs = lshr i32 %{t}_sch, %{t}_sh_sh\n\
                     \x20 %{t}_shm = and i32 %{t}_shs, 3\n\
                     \x20 %{t}_lshi = shl i32 %{t}_shm, 4\n\
                     \x20 %{t}_lsu = or i32 %{t}_lslo, %{t}_lshi\n\
                     \x20 %{t}_lss = sub i32 %{t}_lsu, 32\n\
                     \x20 %{t}_lsf = sitofp i32 %{t}_lss to float\n\
                     \x20 %{t}_dsc = fmul float %{t}_df, %{t}_lsf\n"
                );
                let emit_perm_word = |out: &mut String, tag_w: &str, q_in: &str| -> String {
                    let _ = write!(
                        out,
                        "  %{t}_{tag_w}_q7 = and i32 {q_in}, 117901063\n\
                         \x20 %{t}_{tag_w}_lo = call i32 @llvm.amdgcn.perm(i32 {t1}, i32 {t0}, i32 %{t}_{tag_w}_q7)\n\
                         \x20 %{t}_{tag_w}_hi = call i32 @llvm.amdgcn.perm(i32 {t3}, i32 {t2}, i32 %{t}_{tag_w}_q7)\n\
                         \x20 %{t}_{tag_w}_msb = and i32 {q_in}, 134744072\n\
                         \x20 %{t}_{tag_w}_msh = lshr i32 %{t}_{tag_w}_msb, 1\n\
                         \x20 %{t}_{tag_w}_msk = or i32 %{t}_{tag_w}_msh, 50462976\n\
                         \x20 %{t}_{tag_w}_out = call i32 @llvm.amdgcn.perm(i32 %{t}_{tag_w}_hi, i32 %{t}_{tag_w}_lo, i32 %{t}_{tag_w}_msk)\n"
                    );
                    format!("%{t}_{tag_w}_out")
                };
                let mut lo_vals = Vec::with_capacity(4);
                let mut hi_vals = Vec::with_capacity(4);
                for i in 0..4u32 {
                    let _ = write!(
                        out,
                        "  %{t}_qw{i} = extractelement <4 x i32> {qv}, i32 {i}\n\
                         \x20 %{t}_qh{i} = lshr i32 %{t}_qw{i}, 4\n"
                    );
                    lo_vals.push(emit_perm_word(out, &format!("l{i}"), &format!("%{t}_qw{i}")));
                    hi_vals.push(emit_perm_word(out, &format!("h{i}"), &format!("%{t}_qh{i}")));
                }
                emit_store_vec4_masked(
                    out,
                    0,
                    [&lo_vals[0], &lo_vals[1], &lo_vals[2], &lo_vals[3]],
                );
                emit_store_vec4_masked(
                    out,
                    4,
                    [&hi_vals[0], &hi_vals[1], &hi_vals[2], &hi_vals[3]],
                );
                emit_store_float_masked(out, &item.da_i, da_off_var, &format!("%{t}_dsc"), "lds_da", "da");
            }
            GgmlMmQuantType::Iq4Nl => unreachable!(),
        }
    }
}

fn emit_load_lds_b_frags(
    out: &mut String,
    kname: &str,
    arch: MmqArch,
    sub_n: u32,
    b_off_var: &str,
    k_word_off_var: &str,
) -> Vec<String> {
    emit_load_lds_b_frags_tagged(out, kname, "bf", arch, sub_n, b_off_var, k_word_off_var)
}

fn emit_load_lds_b_frags_tagged(
    out: &mut String,
    kname: &str,
    pfx: &str,
    arch: MmqArch,
    sub_n: u32,
    b_off_var: &str,
    k_word_off_var: &str,
) -> Vec<String> {
    let mut frags = Vec::new();
    match arch {
        MmqArch::CdnaMfma => {
            for ni in 0..sub_n {
                let noff = ni * 16;
                let tag = format!("{pfx}_{ni}");
                let _ = write!(
                    out,
                    "  %{tag}_c0 = add i32 %wn, %l16\n\
                     \x20 %{tag}_c = add i32 %{tag}_c0, {noff}\n\
                     \x20 %{tag}_cs = mul i32 %{tag}_c, {LDS_ROW_STRIDE_I32}\n\
                     \x20 %{tag}_kb = add i32 %{tag}_cs, {b_off_var}\n\
                     \x20 %{tag}_k0 = add i32 %{tag}_kb, {k_word_off_var}\n\
                     \x20 %{tag}_k = add i32 %{tag}_k0, %lk_w\n\
                     \x20 %{tag}_p = getelementptr inbounds i32, ptr addrspace(3) @{kname}.lds_b, i32 %{tag}_k\n\
                     \x20 %{tag}_v = load <2 x i32>, ptr addrspace(3) %{tag}_p, align 8\n\
                     \x20 %{tag}_64 = bitcast <2 x i32> %{tag}_v to i64\n"
                );
                frags.push(format!("%{tag}_64"));
            }
        }
        MmqArch::Gfx11Wmma => {
            for sub16 in 0..2u32 {
                let sw_off = sub16 * 4;
                for ni in 0..sub_n {
                    let noff = ni * 16;
                    let tag = format!("{pfx}_{sub16}_{ni}");
                    let _ = write!(
                        out,
                        "  %{tag}_c0 = add i32 %wn, %l16\n\
                         \x20 %{tag}_c = add i32 %{tag}_c0, {noff}\n\
                         \x20 %{tag}_cs = mul i32 %{tag}_c, {LDS_ROW_STRIDE_I32}\n\
                         \x20 %{tag}_k0 = add i32 %{tag}_cs, {k_word_off_var}\n\
                         \x20 %{tag}_k = add i32 %{tag}_k0, {sw_off}\n\
                         \x20 %{tag}_p = getelementptr inbounds i32, ptr addrspace(3) @{kname}.lds_b, i32 %{tag}_k\n\
                         \x20 %{tag}_v = load <4 x i32>, ptr addrspace(3) %{tag}_p, align 8\n"
                    );
                    frags.push(format!("%{tag}_v"));
                }
            }
        }
        MmqArch::Gfx12Wmma => {
            for sub16 in 0..2u32 {
                let sw_off = sub16 * 4;
                for ni in 0..sub_n {
                    let noff = ni * 16;
                    let tag = format!("{pfx}_{sub16}_{ni}");
                    let _ = write!(
                        out,
                        "  %{tag}_c0 = add i32 %wn, %l16\n\
                         \x20 %{tag}_c = add i32 %{tag}_c0, {noff}\n\
                         \x20 %{tag}_cs = mul i32 %{tag}_c, {LDS_ROW_STRIDE_I32}\n\
                         \x20 %{tag}_k0 = add i32 %{tag}_cs, {k_word_off_var}\n\
                         \x20 %{tag}_k1 = add i32 %{tag}_k0, {sw_off}\n\
                         \x20 %{tag}_k = add i32 %{tag}_k1, %lk_w\n\
                         \x20 %{tag}_p = getelementptr inbounds i32, ptr addrspace(3) @{kname}.lds_b, i32 %{tag}_k\n\
                         \x20 %{tag}_v = load <2 x i32>, ptr addrspace(3) %{tag}_p, align 8\n"
                    );
                    frags.push(format!("%{tag}_v"));
                }
            }
        }
    }
    frags
}

#[allow(clippy::too_many_arguments)]
fn emit_cdna_ksub_mma_only(
    out: &mut String,
    kname: &str,
    sfx: &str,
    tag: &str,
    qtype: GgmlMmQuantType,
    sub_m: u32,
    sub_n: u32,
    a_off_var: &str,
    k_word_off: u32,
    b_frags: &[String],
) -> Vec<String> {
    let mut a_frags = Vec::with_capacity(sub_m as usize);
    for mi in 0..sub_m {
        let moff = mi * 16;
        let atag = format!("{tag}_af_{mi}");
        let _ = write!(
            out,
            "  %{atag}_r0 = add i32 %wm, %l16\n\
             \x20 %{atag}_r = add i32 %{atag}_r0, {moff}\n\
             \x20 %{atag}_rs = mul i32 %{atag}_r, {LDS_ROW_STRIDE_I32}\n\
             \x20 %{atag}_ka = add i32 %{atag}_rs, {a_off_var}\n\
             \x20 %{atag}_k0 = add i32 %{atag}_ka, {k_word_off}\n\
             \x20 %{atag}_k = add i32 %{atag}_k0, %lk_w\n\
             \x20 %{atag}_p = getelementptr inbounds i32, ptr addrspace(3) @{kname}.lds_a{sfx}, i32 %{atag}_k\n\
             \x20 %{atag}_v = load <2 x i32>, ptr addrspace(3) %{atag}_p, align 8\n\
             \x20 %{atag}_64 = bitcast <2 x i32> %{atag}_v to i64\n"
        );
        a_frags.push(format!("%{atag}_64"));
    }
    let mut idots = Vec::new();
    if qtype == GgmlMmQuantType::Q6K {
        let _ = writeln!(out, "  %{tag}_is_h0 = icmp ult i32 %lg, 2");
        for h in 0..2u32 {
            let mut a_masked = Vec::with_capacity(sub_m as usize);
            for mi in 0..sub_m {
                let mtag = format!("{tag}_am{h}_{mi}");
                let _ = writeln!(
                    out,
                    "  %{mtag} = select i1 %{tag}_is_h0, i64 {}, i64 {}",
                    if h == 0 { &a_frags[mi as usize] } else { "0" },
                    if h == 0 { "0" } else { &a_frags[mi as usize] }
                );
                a_masked.push(format!("%{mtag}"));
            }
            for mi in 0..sub_m {
                for ni in 0..sub_n {
                    let idot = format!("%{tag}_id{h}_{mi}_{ni}");
                    let _ = writeln!(
                        out,
                        "  {idot} = call <4 x i32> @llvm.amdgcn.mfma.i32.16x16x32.i8(i64 {}, i64 {}, <4 x i32> zeroinitializer, i32 0, i32 0, i32 0)",
                        a_masked[mi as usize],
                        b_frags[ni as usize]
                    );
                    idots.push(idot);
                }
            }
        }
    } else {
        for mi in 0..sub_m {
            for ni in 0..sub_n {
                let idot = format!("%{tag}_id_{mi}_{ni}");
                let _ = writeln!(
                    out,
                    "  {idot} = call <4 x i32> @llvm.amdgcn.mfma.i32.16x16x32.i8(i64 {}, i64 {}, <4 x i32> zeroinitializer, i32 0, i32 0, i32 0)",
                    a_frags[mi as usize],
                    b_frags[ni as usize]
                );
                idots.push(idot);
            }
        }
    }
    idots
}

#[allow(clippy::too_many_arguments)]
fn emit_cdna_ksub_scale_only(
    out: &mut String,
    kname: &str,
    sfx: &str,
    tag: &str,
    qtype: GgmlMmQuantType,
    bm: u32,
    sub_m: u32,
    sub_n: u32,
    da_off_var: &str,
    ma_off_var: &str,
    s_off_const: u32,
    dy_vals: &[String],
    sy_vals: &[String],
    idots: &[String],
    cur_f: &[String],
) -> Vec<String> {
    let mut out_f = cur_f.to_vec();
    let tiles = (sub_m * sub_n) as usize;
    if qtype == GgmlMmQuantType::Q6K {
        for h in 0..2u32 {
            let h_off = h * bm;
            let mut dw_vecs = Vec::with_capacity(sub_m as usize);
            for mi in 0..sub_m {
                let moff = mi * 16;
                let dt = format!("{tag}_dw{h}_{mi}");
                let _ = write!(
                    out,
                    "  %{dt}_row0 = add i32 %wm, {moff}\n\
                     \x20 %{dt}_l4 = shl i32 %lg, 2\n\
                     \x20 %{dt}_row = add i32 %{dt}_row0, %{dt}_l4\n\
                     \x20 %{dt}_di0 = add i32 %{dt}_row, {s_off_const}\n\
                     \x20 %{dt}_di1 = add i32 %{dt}_di0, {h_off}\n\
                     \x20 %{dt}_di = add i32 %{dt}_di1, {da_off_var}\n\
                     \x20 %{dt}_dp = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_da{sfx}, i32 %{dt}_di\n\
                     \x20 %{dt}_vec = load <4 x float>, ptr addrspace(3) %{dt}_dp, align 16\n"
                );
                dw_vecs.push(format!("%{dt}_vec"));
            }
            for mi in 0..sub_m {
                for ni in 0..sub_n {
                    let slot = (mi * sub_n + ni) as usize;
                    let idot = &idots[(h as usize) * tiles + slot];
                    let mut fv = out_f[slot].clone();
                    let dy = &dy_vals[ni as usize];
                    for e in 0..4u32 {
                        let p = format!("{tag}_q6_{h}_{mi}_{ni}_{e}");
                        let _ = write!(
                            out,
                            "  %{p}_de = extractelement <4 x i32> {idot}, i32 {e}\n\
                             \x20 %{p}_df = sitofp i32 %{p}_de to float\n\
                             \x20 %{p}_dw = extractelement <4 x float> {}, i32 {e}\n\
                             \x20 %{p}_sc = fmul float %{p}_dw, {dy}\n\
                             \x20 %{p}_old = extractelement <4 x float> {fv}, i32 {e}\n\
                             \x20 %{p}_new = call float @llvm.fma.f32(float %{p}_sc, float %{p}_df, float %{p}_old)\n\
                             \x20 %{p}_nv = insertelement <4 x float> {fv}, float %{p}_new, i32 {e}\n",
                            dw_vecs[mi as usize]
                        );
                        fv = format!("%{p}_nv");
                    }
                    out_f[slot] = fv;
                }
            }
        }
    } else {
        let mut dw_vecs = Vec::with_capacity(sub_m as usize);
        let mut mw_vecs = Vec::with_capacity(sub_m as usize);
        for mi in 0..sub_m {
            let moff = mi * 16;
            let dt = format!("{tag}_dw_{mi}");
            let _ = write!(
                out,
                "  %{dt}_row0 = add i32 %wm, {moff}\n\
                 \x20 %{dt}_l4 = shl i32 %lg, 2\n\
                 \x20 %{dt}_row = add i32 %{dt}_row0, %{dt}_l4\n\
                 \x20 %{dt}_di0 = add i32 %{dt}_row, {s_off_const}\n\
                 \x20 %{dt}_di = add i32 %{dt}_di0, {da_off_var}\n\
                 \x20 %{dt}_dp = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_da{sfx}, i32 %{dt}_di\n\
                 \x20 %{dt}_vec = load <4 x float>, ptr addrspace(3) %{dt}_dp, align 16\n"
            );
            dw_vecs.push(format!("%{dt}_vec"));
            if MmqTileVariant::has_x_min(qtype) {
                let _ = write!(
                    out,
                    "  %{dt}_mi = add i32 %{dt}_di0, {ma_off_var}\n\
                     \x20 %{dt}_mp = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_ma{sfx}, i32 %{dt}_mi\n\
                     \x20 %{dt}_mvec = load <4 x float>, ptr addrspace(3) %{dt}_mp, align 16\n"
                );
                mw_vecs.push(format!("%{dt}_mvec"));
            }
        }
        for mi in 0..sub_m {
            for ni in 0..sub_n {
                let slot = (mi * sub_n + ni) as usize;
                let idot = &idots[slot];
                let mut fv = out_f[slot].clone();
                let dy = &dy_vals[ni as usize];
                let sy = sy_vals.get(ni as usize);
                for e in 0..4u32 {
                    let p = format!("{tag}_sc_{mi}_{ni}_{e}");
                    let _ = write!(
                        out,
                        "  %{p}_de = extractelement <4 x i32> {idot}, i32 {e}\n\
                         \x20 %{p}_df = sitofp i32 %{p}_de to float\n\
                         \x20 %{p}_dw = extractelement <4 x float> {}, i32 {e}\n\
                         \x20 %{p}_old = extractelement <4 x float> {fv}, i32 {e}\n",
                        dw_vecs[mi as usize]
                    );
                    match qtype {
                        GgmlMmQuantType::Q4_0 | GgmlMmQuantType::Q8_0 | GgmlMmQuantType::Iq4Xs => {
                            let _ = write!(
                                out,
                                "  %{p}_dwy = fmul float %{p}_dw, {dy}\n\
                                 \x20 %{p}_new = call float @llvm.fma.f32(float %{p}_dwy, float %{p}_df, float %{p}_old)\n"
                            );
                        }
                        GgmlMmQuantType::Q4_1 => {
                            let sy_v = sy.expect("Q4_1 has sy");
                            let _ = write!(
                                out,
                                "  %{p}_dwy = fmul float %{p}_dw, {dy}\n\
                                 \x20 %{p}_mw = extractelement <4 x float> {}, i32 {e}\n\
                                 \x20 %{p}_o1 = call float @llvm.fma.f32(float %{p}_mw, float {sy_v}, float %{p}_old)\n\
                                 \x20 %{p}_new = call float @llvm.fma.f32(float %{p}_dwy, float %{p}_df, float %{p}_o1)\n",
                                mw_vecs[mi as usize]
                            );
                        }
                        GgmlMmQuantType::Q4K | GgmlMmQuantType::Q5K => {
                            let sy_v = sy.expect("Q4K/Q5K has sy");
                            let _ = write!(
                                out,
                                "  %{p}_dwy = fmul float %{p}_dw, {dy}\n\
                                 \x20 %{p}_mw = extractelement <4 x float> {}, i32 {e}\n\
                                 \x20 %{p}_nmw = fneg float %{p}_mw\n\
                                 \x20 %{p}_o1 = call float @llvm.fma.f32(float %{p}_nmw, float {sy_v}, float %{p}_old)\n\
                                 \x20 %{p}_new = call float @llvm.fma.f32(float %{p}_dwy, float %{p}_df, float %{p}_o1)\n",
                                mw_vecs[mi as usize]
                            );
                        }
                        GgmlMmQuantType::Q6K | GgmlMmQuantType::Iq4Nl => unreachable!(),
                    }
                    let _ = writeln!(
                        out,
                        "  %{p}_nv = insertelement <4 x float> {fv}, float %{p}_new, i32 {e}"
                    );
                    fv = format!("%{p}_nv");
                }
                out_f[slot] = fv;
            }
        }
    }
    out_f
}

#[allow(clippy::too_many_arguments)]
fn emit_cdna_compute_unrolled(
    out: &mut String,
    kname: &str,
    variant: MmqTileVariant,
    qtype: GgmlMmQuantType,
    sub_m: u32,
    sub_n: u32,
    r_a: &str,
    r_da: &str,
    r_ma: &str,
    r_b: &str,
    r_db: &str,
    init_f: &[Vec<String>],
) -> Vec<Vec<String>> {
    let bm = variant.bm();
    let bn = variant.bn();
    let num_acc_sets = if variant.has_glu() { 2usize } else { 1usize };
    let mut cur_f = init_f.to_vec();
    let batch = if variant == MmqTileVariant::IdGluT64x32Sb {
        2usize
    } else if (sub_m as usize * sub_n as usize * num_acc_sets) <= 4 {
        4usize
    } else {
        2usize
    };
    for batch_start in (0..4usize).step_by(batch) {
        let mut batch_dots: Vec<Vec<Vec<String>>> = Vec::with_capacity(batch);
        for ks in batch_start..(batch_start + batch) {
            let k_word_off = (ks as u32) * 8;
            let b_frags = emit_load_lds_b_frags_tagged(
                out,
                kname,
                &format!("bf_{ks}"),
                MmqArch::CdnaMfma,
                sub_n,
                r_b,
                &k_word_off.to_string(),
            );
            let mut per_set = Vec::with_capacity(num_acc_sets);
            for sidx in 0..num_acc_sets {
                let sfx = if sidx == 0 { "" } else { "_g" };
                let tag = format!("k{ks}_{}", if sidx == 0 { "u" } else { "g" });
                per_set.push(emit_cdna_ksub_mma_only(
                    out,
                    kname,
                    sfx,
                    &tag,
                    qtype,
                    sub_m,
                    sub_n,
                    r_a,
                    k_word_off,
                    &b_frags,
                ));
            }
            batch_dots.push(per_set);
        }
        for (bi, ks) in (batch_start..(batch_start + batch)).enumerate() {
            let ks_bn = (ks as u32) * bn;
            let ks_bm = (ks as u32) * bm;
            let s_off_const = if qtype == GgmlMmQuantType::Q6K {
                ks_bm * 2
            } else {
                ks_bm
            };
            let mut dy_vals = Vec::with_capacity(sub_n as usize);
            let mut sy_vals = Vec::with_capacity(sub_n as usize);
            for ni in 0..sub_n {
                let ni16 = ni * 16;
                let _ = write!(
                    out,
                    "  %dy_{ks}_{ni}_c0 = add i32 %wn, %l16\n\
                     \x20 %dy_{ks}_{ni}_co = add i32 %dy_{ks}_{ni}_c0, {ks_bn}\n\
                     \x20 %dy_{ks}_{ni}_i0 = add i32 %dy_{ks}_{ni}_co, {ni16}\n\
                     \x20 %dy_{ks}_{ni}_i = add i32 %dy_{ks}_{ni}_i0, {r_db}\n\
                     \x20 %dy_{ks}_{ni}_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_db, i32 %dy_{ks}_{ni}_i\n\
                     \x20 %dy_{ks}_{ni}_v = load float, ptr addrspace(3) %dy_{ks}_{ni}_p, align 4\n"
                );
                dy_vals.push(format!("%dy_{ks}_{ni}_v"));
                if MmqTileVariant::y_uses_ds4(qtype) {
                    let _ = write!(
                        out,
                        "  %sy_{ks}_{ni}_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_sb, i32 %dy_{ks}_{ni}_i\n\
                         \x20 %sy_{ks}_{ni}_v = load float, ptr addrspace(3) %sy_{ks}_{ni}_p, align 4\n"
                    );
                    sy_vals.push(format!("%sy_{ks}_{ni}_v"));
                }
            }
            for sidx in 0..num_acc_sets {
                let sfx = if sidx == 0 { "" } else { "_g" };
                let tag = format!("k{ks}_{}", if sidx == 0 { "u" } else { "g" });
                cur_f[sidx] = emit_cdna_ksub_scale_only(
                    out,
                    kname,
                    sfx,
                    &tag,
                    qtype,
                    bm,
                    sub_m,
                    sub_n,
                    r_da,
                    r_ma,
                    s_off_const,
                    &dy_vals,
                    &sy_vals,
                    &batch_dots[bi][sidx],
                    &cur_f[sidx],
                );
            }
        }
    }
    cur_f
}

#[allow(clippy::too_many_arguments)]
fn emit_ksub_mma_and_scale(
    out: &mut String,
    kname: &str,
    sfx: &str,
    tag: &str,
    arch: MmqArch,
    qtype: GgmlMmQuantType,
    bm: u32,
    sub_m: u32,
    sub_n: u32,
    s_off_var: &str,
    k_word_off_var: &str,
    b_frags: &[String],
    dy_vals: &[String],
    sy_vals: &[String],
    cur_f: &[String],
) -> Vec<String> {
    let mut out_f = cur_f.to_vec();
    let acc_lanes = if arch == MmqArch::CdnaMfma { 4u32 } else { 8u32 };

    match arch {
        MmqArch::CdnaMfma => {
            // Load A fragments (`<2 x i32>` -> `i64`)
            let mut a_frags = Vec::with_capacity(sub_m as usize);
            for mi in 0..sub_m {
                let moff = mi * 16;
                let atag = format!("{tag}_af_{mi}");
                let _ = write!(
                    out,
                    "  %{atag}_r0 = add i32 %wm, %l16\n\
                     \x20 %{atag}_r = add i32 %{atag}_r0, {moff}\n\
                     \x20 %{atag}_rs = mul i32 %{atag}_r, {LDS_ROW_STRIDE_I32}\n\
                     \x20 %{atag}_k0 = add i32 %{atag}_rs, {k_word_off_var}\n\
                     \x20 %{atag}_k = add i32 %{atag}_k0, %lk_w\n\
                     \x20 %{atag}_p = getelementptr inbounds i32, ptr addrspace(3) @{kname}.lds_a{sfx}, i32 %{atag}_k\n\
                     \x20 %{atag}_v = load <2 x i32>, ptr addrspace(3) %{atag}_p, align 8\n\
                     \x20 %{atag}_64 = bitcast <2 x i32> %{atag}_v to i64\n"
                );
                a_frags.push(format!("%{atag}_64"));
            }
            if qtype == GgmlMmQuantType::Q6K {
                let _ = writeln!(out, "  %{tag}_is_h0 = icmp ult i32 %lg, 2");
                for h in 0..2u32 {
                    let h_off = h * bm;
                    let mut dw_vecs = Vec::with_capacity(sub_m as usize);
                    for mi in 0..sub_m {
                        let moff = mi * 16;
                        let dt = format!("{tag}_dw{h}_{mi}");
                        let _ = write!(
                            out,
                            "  %{dt}_row0 = add i32 %wm, {moff}\n\
                             \x20 %{dt}_l4 = shl i32 %lg, 2\n\
                             \x20 %{dt}_row = add i32 %{dt}_row0, %{dt}_l4\n\
                             \x20 %{dt}_di0 = add i32 %{dt}_row, {s_off_var}\n\
                             \x20 %{dt}_di = add i32 %{dt}_di0, {h_off}\n\
                             \x20 %{dt}_dp = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_da{sfx}, i32 %{dt}_di\n\
                             \x20 %{dt}_vec = load <4 x float>, ptr addrspace(3) %{dt}_dp, align 16\n"
                        );
                        dw_vecs.push(format!("%{dt}_vec"));
                    }
                    let mut a_masked = Vec::with_capacity(sub_m as usize);
                    for mi in 0..sub_m {
                        let mtag = format!("{tag}_am{h}_{mi}");
                        let _ = writeln!(
                            out,
                            "  %{mtag} = select i1 %{tag}_is_h0, i64 {}, i64 {}",
                            if h == 0 { &a_frags[mi as usize] } else { "0" },
                            if h == 0 { "0" } else { &a_frags[mi as usize] }
                        );
                        a_masked.push(format!("%{mtag}"));
                    }
                    out.push_str("  call void @llvm.amdgcn.sched.group.barrier(i32 8, i32 1, i32 0)\n");
                    // Emit MFMAs back-to-back first so MFMA pipe stays continuously busy
                    for mi in 0..sub_m {
                        for ni in 0..sub_n {
                            let idot = format!("%{tag}_id{h}_{mi}_{ni}");
                            let _ = writeln!(
                                out,
                                "  {idot} = call <4 x i32> @llvm.amdgcn.mfma.i32.16x16x32.i8(i64 {}, i64 {}, <4 x i32> zeroinitializer, i32 0, i32 0, i32 0)",
                                a_masked[mi as usize],
                                b_frags[ni as usize]
                            );
                        }
                    }
                    for mi in 0..sub_m {
                        for ni in 0..sub_n {
                            let slot = (mi * sub_n + ni) as usize;
                            let idot = format!("%{tag}_id{h}_{mi}_{ni}");
                            let mut fv = out_f[slot].clone();
                            let dy = &dy_vals[ni as usize];
                            for e in 0..4u32 {
                                let p = format!("{tag}_q6_{h}_{mi}_{ni}_{e}");
                                let _ = write!(
                                    out,
                                    "  %{p}_de = extractelement <4 x i32> {idot}, i32 {e}\n\
                                     \x20 %{p}_df = sitofp i32 %{p}_de to float\n\
                                     \x20 %{p}_dw = extractelement <4 x float> {}, i32 {e}\n\
                                     \x20 %{p}_sc = fmul float %{p}_dw, {dy}\n\
                                     \x20 %{p}_old = extractelement <4 x float> {fv}, i32 {e}\n\
                                     \x20 %{p}_new = call float @llvm.fma.f32(float %{p}_sc, float %{p}_df, float %{p}_old)\n\
                                     \x20 %{p}_nv = insertelement <4 x float> {fv}, float %{p}_new, i32 {e}\n",
                                    dw_vecs[mi as usize]
                                );
                                fv = format!("%{p}_nv");
                            }
                            out_f[slot] = fv;
                        }
                    }
                }
            } else {
                let mut dw_vecs = Vec::with_capacity(sub_m as usize);
                let mut mw_vecs = Vec::with_capacity(sub_m as usize);
                for mi in 0..sub_m {
                    let moff = mi * 16;
                    let dt = format!("{tag}_dw_{mi}");
                    let _ = write!(
                        out,
                        "  %{dt}_row0 = add i32 %wm, {moff}\n\
                         \x20 %{dt}_l4 = shl i32 %lg, 2\n\
                         \x20 %{dt}_row = add i32 %{dt}_row0, %{dt}_l4\n\
                         \x20 %{dt}_di = add i32 %{dt}_row, {s_off_var}\n\
                         \x20 %{dt}_dp = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_da{sfx}, i32 %{dt}_di\n\
                         \x20 %{dt}_vec = load <4 x float>, ptr addrspace(3) %{dt}_dp, align 16\n"
                    );
                    dw_vecs.push(format!("%{dt}_vec"));
                    if MmqTileVariant::has_x_min(qtype) {
                        let _ = write!(
                            out,
                            "  %{dt}_mp = getelementptr inbounds float, ptr addrspace(3) @{kname}.lds_ma{sfx}, i32 %{dt}_di\n\
                             \x20 %{dt}_mvec = load <4 x float>, ptr addrspace(3) %{dt}_mp, align 16\n"
                        );
                        mw_vecs.push(format!("%{dt}_mvec"));
                    }
                }
                out.push_str("  call void @llvm.amdgcn.sched.group.barrier(i32 8, i32 1, i32 0)\n");
                // Emit MFMAs back-to-back first before VALU dequant
                for mi in 0..sub_m {
                    for ni in 0..sub_n {
                        let idot = format!("%{tag}_id_{mi}_{ni}");
                        let _ = writeln!(
                            out,
                            "  {idot} = call <4 x i32> @llvm.amdgcn.mfma.i32.16x16x32.i8(i64 {}, i64 {}, <4 x i32> zeroinitializer, i32 0, i32 0, i32 0)",
                            a_frags[mi as usize],
                            b_frags[ni as usize]
                        );
                    }
                }
                for mi in 0..sub_m {
                    for ni in 0..sub_n {
                        let slot = (mi * sub_n + ni) as usize;
                        let idot = format!("%{tag}_id_{mi}_{ni}");
                        let mut fv = out_f[slot].clone();
                        let dy = &dy_vals[ni as usize];
                        let sy = sy_vals.get(ni as usize);
                        for e in 0..4u32 {
                            let p = format!("{tag}_sc_{mi}_{ni}_{e}");
                            let _ = write!(
                                out,
                                "  %{p}_de = extractelement <4 x i32> {idot}, i32 {e}\n\
                                 \x20 %{p}_df = sitofp i32 %{p}_de to float\n\
                                 \x20 %{p}_dw = extractelement <4 x float> {}, i32 {e}\n\
                                 \x20 %{p}_old = extractelement <4 x float> {fv}, i32 {e}\n",
                                dw_vecs[mi as usize]
                            );
                            match qtype {
                                GgmlMmQuantType::Q4_0 | GgmlMmQuantType::Q8_0 | GgmlMmQuantType::Iq4Xs => {
                                    let _ = write!(
                                        out,
                                        "  %{p}_dwy = fmul float %{p}_dw, {dy}\n\
                                         \x20 %{p}_new = call float @llvm.fma.f32(float %{p}_dwy, float %{p}_df, float %{p}_old)\n"
                                    );
                                }
                                GgmlMmQuantType::Q4_1 => {
                                    let sy_v = sy.expect("Q4_1 has sy");
                                    let _ = write!(
                                        out,
                                        "  %{p}_dwy = fmul float %{p}_dw, {dy}\n\
                                         \x20 %{p}_mw = extractelement <4 x float> {}, i32 {e}\n\
                                         \x20 %{p}_o1 = call float @llvm.fma.f32(float %{p}_mw, float {sy_v}, float %{p}_old)\n\
                                         \x20 %{p}_new = call float @llvm.fma.f32(float %{p}_dwy, float %{p}_df, float %{p}_o1)\n",
                                        mw_vecs[mi as usize]
                                    );
                                }
                                GgmlMmQuantType::Q4K | GgmlMmQuantType::Q5K => {
                                    let sy_v = sy.expect("Q4K/Q5K has sy");
                                    let _ = write!(
                                        out,
                                        "  %{p}_dwy = fmul float %{p}_dw, {dy}\n\
                                         \x20 %{p}_mw = extractelement <4 x float> {}, i32 {e}\n\
                                         \x20 %{p}_nmw = fneg float %{p}_mw\n\
                                         \x20 %{p}_o1 = call float @llvm.fma.f32(float %{p}_nmw, float {sy_v}, float %{p}_old)\n\
                                         \x20 %{p}_new = call float @llvm.fma.f32(float %{p}_dwy, float %{p}_df, float %{p}_o1)\n",
                                        mw_vecs[mi as usize]
                                    );
                                }
                                GgmlMmQuantType::Q6K | GgmlMmQuantType::Iq4Nl => unreachable!(),
                            }
                            let _ = writeln!(
                                out,
                                "  %{p}_nv = insertelement <4 x float> {fv}, float %{p}_new, i32 {e}"
                            );
                            fv = format!("%{p}_nv");
                        }
                        out_f[slot] = fv;
                    }
                }
            }
        }
        MmqArch::Gfx11Wmma | MmqArch::Gfx12Wmma => {
            // RDNA3 (`<4 x i32>`) / RDNA4 (`<2 x i32>`): execute two `16x16x16` WMMAs per `k_sub=32`.
            let vec_ty = if arch == MmqArch::Gfx11Wmma {
                "<4 x i32>"
            } else {
                "<2 x i32>"
            };
            // Defer `lds_da`/`lds_ma` loads until after WMMA instructions so scale values never stay live across WMMA.
            let load_rdna_scale = |out: &mut String, mi: u32, e: u32, h_off: u32, arr: &str, dt: &str| {
                let tm = mi * 16;
                match arch {
                    MmqArch::Gfx11Wmma => {
                        let off = tm + 2 * e + h_off;
                        let _ = write!(
                            out,
                            "  %{dt}_r0 = add i32 %wm, {off}\n\
                             \x20 %{dt}_r1 = add i32 %{dt}_r0, %lg\n\
                             \x20 %{dt}_r = add i32 %{dt}_r1, {s_off_var}\n\
                             \x20 %{dt}_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.{arr}{sfx}, i32 %{dt}_r\n\
                             \x20 %{dt}_v = load float, ptr addrspace(3) %{dt}_p, align 4\n"
                        );
                    }
                    MmqArch::Gfx12Wmma => {
                        let off = tm + e + h_off;
                        let _ = write!(
                            out,
                            "  %{dt}_r0 = add i32 %wm, {off}\n\
                             \x20 %{dt}_lg8 = shl i32 %lg, 3\n\
                             \x20 %{dt}_r1 = add i32 %{dt}_r0, %{dt}_lg8\n\
                             \x20 %{dt}_r = add i32 %{dt}_r1, {s_off_var}\n\
                             \x20 %{dt}_p = getelementptr inbounds float, ptr addrspace(3) @{kname}.{arr}{sfx}, i32 %{dt}_r\n\
                             \x20 %{dt}_v = load float, ptr addrspace(3) %{dt}_p, align 4\n"
                        );
                    }
                    MmqArch::CdnaMfma => unreachable!(),
                }
            };

            let mut acc32: Vec<String> = (0..(sub_m * sub_n))
                .map(|_| "zeroinitializer".to_owned())
                .collect();

            for sub16 in 0..2u32 {
                let sw_off = sub16 * 4;
                let mut a_sub = Vec::with_capacity(sub_m as usize);
                for mi in 0..sub_m {
                    let moff = mi * 16;
                    let atag = format!("{tag}_raf{sub16}_{mi}");
                    if arch == MmqArch::Gfx11Wmma {
                        let _ = write!(
                            out,
                            "  %{atag}_r0 = add i32 %wm, %l16\n\
                             \x20 %{atag}_r = add i32 %{atag}_r0, {moff}\n\
                             \x20 %{atag}_rs = mul i32 %{atag}_r, {LDS_ROW_STRIDE_I32}\n\
                             \x20 %{atag}_k0 = add i32 %{atag}_rs, {k_word_off_var}\n\
                             \x20 %{atag}_k = add i32 %{atag}_k0, {sw_off}\n\
                             \x20 %{atag}_p = getelementptr inbounds i32, ptr addrspace(3) @{kname}.lds_a{sfx}, i32 %{atag}_k\n\
                             \x20 %{atag}_v = load {vec_ty}, ptr addrspace(3) %{atag}_p, align 8\n"
                        );
                    } else {
                        let _ = write!(
                            out,
                            "  %{atag}_r0 = add i32 %wm, %l16\n\
                             \x20 %{atag}_r = add i32 %{atag}_r0, {moff}\n\
                             \x20 %{atag}_rs = mul i32 %{atag}_r, {LDS_ROW_STRIDE_I32}\n\
                             \x20 %{atag}_k0 = add i32 %{atag}_rs, {k_word_off_var}\n\
                             \x20 %{atag}_k1 = add i32 %{atag}_k0, {sw_off}\n\
                             \x20 %{atag}_k = add i32 %{atag}_k1, %lk_w\n\
                             \x20 %{atag}_p = getelementptr inbounds i32, ptr addrspace(3) @{kname}.lds_a{sfx}, i32 %{atag}_k\n\
                             \x20 %{atag}_v = load {vec_ty}, ptr addrspace(3) %{atag}_p, align 8\n"
                        );
                    }
                    a_sub.push(format!("%{atag}_v"));
                }
                for mi in 0..sub_m {
                    for ni in 0..sub_n {
                        let slot = (mi * sub_n + ni) as usize;
                        let b_slot = (sub16 * sub_n + ni) as usize;
                        let c_in = if qtype == GgmlMmQuantType::Q6K || sub16 == 0 {
                            "zeroinitializer"
                        } else {
                            &acc32[slot]
                        };
                        let res = format!("%{tag}_w{sub16}_{mi}_{ni}");
                        let _ = writeln!(
                            out,
                            "  {res} = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8(i1 true, {vec_ty} {}, i1 true, {vec_ty} {}, <8 x i32> {c_in}, i1 false)",
                            a_sub[mi as usize], b_frags[b_slot]
                        );
                        if qtype == GgmlMmQuantType::Q6K {
                            let h_off = sub16 * bm;
                            let mut fv = out_f[slot].clone();
                            let dy = &dy_vals[ni as usize];
                            for e in 0..8u32 {
                                let dt = format!("{tag}_rd{sub16}_{mi}_{ni}_{e}");
                                load_rdna_scale(out, mi, e, h_off, "lds_da", &dt);
                                let p = format!("{tag}_rq6_{sub16}_{mi}_{ni}_{e}");
                                let _ = write!(
                                    out,
                                    "  %{p}_de = extractelement <8 x i32> {res}, i32 {e}\n\
                                     \x20 %{p}_df = sitofp i32 %{p}_de to float\n\
                                     \x20 %{p}_sc = fmul float %{dt}_v, {dy}\n\
                                     \x20 %{p}_old = extractelement <{acc_lanes} x float> {fv}, i32 {e}\n\
                                     \x20 %{p}_new = call float @llvm.fma.f32(float %{p}_sc, float %{p}_df, float %{p}_old)\n\
                                     \x20 %{p}_nv = insertelement <{acc_lanes} x float> {fv}, float %{p}_new, i32 {e}\n"
                                );
                                fv = format!("%{p}_nv");
                            }
                            out_f[slot] = fv;
                        } else {
                            acc32[slot] = res;
                        }
                    }
                }
            }

            if qtype != GgmlMmQuantType::Q6K {
                for mi in 0..sub_m {
                    for ni in 0..sub_n {
                        let slot = (mi * sub_n + ni) as usize;
                        let mut fv = out_f[slot].clone();
                        let dy = &dy_vals[ni as usize];
                        let sy = sy_vals.get(ni as usize);
                        for e in 0..8u32 {
                            let dt = format!("{tag}_rd_{mi}_{ni}_{e}");
                            load_rdna_scale(out, mi, e, 0, "lds_da", &dt);
                            let dw = format!("%{dt}_v");
                            let p = format!("{tag}_rsc_{mi}_{ni}_{e}");
                            let _ = write!(
                                out,
                                "  %{p}_de = extractelement <8 x i32> {}, i32 {e}\n\
                                 \x20 %{p}_df = sitofp i32 %{p}_de to float\n\
                                 \x20 %{p}_old = extractelement <8 x float> {fv}, i32 {e}\n\
                                 \x20 %{p}_dwy = fmul float {dw}, {dy}\n",
                                acc32[slot]
                            );
                            match qtype {
                                GgmlMmQuantType::Q4_0 | GgmlMmQuantType::Q8_0 | GgmlMmQuantType::Iq4Xs => {
                                    let _ = writeln!(
                                        out,
                                        "  %{p}_new = call float @llvm.fma.f32(float %{p}_dwy, float %{p}_df, float %{p}_old)"
                                    );
                                }
                                GgmlMmQuantType::Q4_1 => {
                                    let sy_v = sy.expect("Q4_1 has sy");
                                    let mt = format!("{tag}_rm_{mi}_{ni}_{e}");
                                    load_rdna_scale(out, mi, e, 0, "lds_ma", &mt);
                                    let _ = write!(
                                        out,
                                        "  %{p}_o1 = call float @llvm.fma.f32(float %{mt}_v, float {sy_v}, float %{p}_old)\n\
                                         \x20 %{p}_new = call float @llvm.fma.f32(float %{p}_dwy, float %{p}_df, float %{p}_o1)\n"
                                    );
                                }
                                GgmlMmQuantType::Q4K | GgmlMmQuantType::Q5K => {
                                    let sy_v = sy.expect("Q4K/Q5K has sy");
                                    let mt = format!("{tag}_rm_{mi}_{ni}_{e}");
                                    load_rdna_scale(out, mi, e, 0, "lds_ma", &mt);
                                    let _ = write!(
                                        out,
                                        "  %{p}_nmw = fneg float %{mt}_v\n\
                                         \x20 %{p}_o1 = call float @llvm.fma.f32(float %{p}_nmw, float {sy_v}, float %{p}_old)\n\
                                         \x20 %{p}_new = call float @llvm.fma.f32(float %{p}_dwy, float %{p}_df, float %{p}_o1)\n"
                                    );
                                }
                                GgmlMmQuantType::Q6K | GgmlMmQuantType::Iq4Nl => unreachable!(),
                            }
                            let _ = writeln!(
                                out,
                                "  %{p}_nv = insertelement <8 x float> {fv}, float %{p}_new, i32 {e}"
                            );
                            fv = format!("%{p}_nv");
                        }
                        out_f[slot] = fv;
                    }
                }
            }
        }
    }

    out_f
}

#[allow(clippy::too_many_arguments)]
fn emit_epilogue(
    out: &mut String,
    kname: &str,
    arch: MmqArch,
    variant: MmqTileVariant,
    sub_m: u32,
    sub_n: u32,
    acc_lanes: u32,
    supports_split_k: bool,
) {
    let _ = write!(
        out,
        "  %er_base = add i32 %row_base, %wm\n\
         \x20 %ec_base = add i32 %col_base, %wn\n\
         \x20 %ec_col0 = add i32 %ec_base, %l16\n\
         \x20 %ec_rel0 = add i32 %wn, %l16\n"
    );
    if arch == MmqArch::CdnaMfma {
        out.push_str("  %el_shift = shl i32 %lg, 2\n");
    } else if arch == MmqArch::Gfx12Wmma {
        out.push_str("  %el_shift = shl i32 %lg, 3\n");
    }

    let can_vec4 = matches!(arch, MmqArch::CdnaMfma | MmqArch::Gfx12Wmma)
        && acc_lanes.is_multiple_of(4);
    if variant.is_few() {
        out.push_str(
            "  %ep_bf16_bit = and i32 %_moe_pad, 1\n\
             \x20 %ep_is_bf16 = icmp ne i32 %ep_bf16_bit, 0\n\
             \x20 %ep_not_bf16 = icmp eq i32 %ep_bf16_bit, 0\n",
        );
    }
    if can_vec4 {
        let _ = write!(
            out,
            "  %ep_dst_i64 = ptrtoint ptr addrspace(1) %dst_ptr to i64\n\
             \x20 %ep_dst_al = and i64 %ep_dst_i64, 15\n\
             \x20 %ep_dst_aok = icmp eq i64 %ep_dst_al, 0\n\
             \x20 %ep_scd_al = and i32 %stride_col_dst, 3\n\
             \x20 %ep_scd_aok = icmp eq i32 %ep_scd_al, 0\n\
             \x20 %ep_m_al = and i32 %nrows_x, 3\n\
             \x20 %ep_m_aok = icmp eq i32 %ep_m_al, 0\n\
             \x20 %ep_vec4_0 = and i1 %ep_dst_aok, %ep_scd_aok\n\
             \x20 %ep_vec4_1 = and i1 %ep_vec4_0, %ep_m_aok\n"
        );
        let mut cur_cond = "%ep_vec4_1";
        if !variant.is_moe() {
            out.push_str(
                "  %ep_db_al = and i64 %dst_batch, 3\n\
                 \x20 %ep_db_aok = icmp eq i64 %ep_db_al, 0\n\
                 \x20 %ep_vec4_2 = and i1 %ep_vec4_1, %ep_db_aok\n",
            );
            cur_cond = "%ep_vec4_2";
        }
        if variant.is_few() {
            let _ = writeln!(out, "  %ep_vec4_nb = and i1 {cur_cond}, %ep_not_bf16");
            cur_cond = "%ep_vec4_nb";
        }
        if supports_split_k {
            let _ = write!(
                out,
                "  %ep_not_sk = xor i1 %sk_gt1, true\n\
                 \x20 %ep_vec4_ok = and i1 {cur_cond}, %ep_not_sk\n"
            );
        } else {
            let _ = writeln!(out, "  %ep_vec4_ok = and i1 {cur_cond}, true");
        }
    }

    out.push_str("  br label %epc_0\n\n");
    for ni in 0..sub_n {
        let tn = ni * 16;
        let next_col_lbl = if ni + 1 < sub_n {
            format!("epc_{}", ni + 1)
        } else {
            "exit_ret".to_owned()
        };
        let _ = writeln!(out, "epc_{ni}:");
        // Hoist column bounds check, MoE `lds_ids` load, and column base offset once per column.
        if variant.is_moe() {
            let _ = write!(
                out,
                "  %epc_{ni}_crel = add i32 %ec_rel0, {tn}\n\
                 \x20 %epc_{ni}_cok = icmp ult i32 %epc_{ni}_crel, %j_sup\n\
                 \x20 br i1 %epc_{ni}_cok, label %epc_{ni}_body, label %{next_col_lbl}\n\n\
                 epc_{ni}_body:\n\
                 \x20 %epc_{ni}_idp = getelementptr inbounds i32, ptr addrspace(3) @{kname}.lds_ids, i32 %epc_{ni}_crel\n\
                 \x20 %epc_{ni}_c = load i32, ptr addrspace(3) %epc_{ni}_idp, align 4\n"
            );
        } else {
            let _ = write!(
                out,
                "  %epc_{ni}_c = add i32 %ec_col0, {tn}\n\
                 \x20 %epc_{ni}_cok = icmp ult i32 %epc_{ni}_c, %ncols_dst\n\
                 \x20 br i1 %epc_{ni}_cok, label %epc_{ni}_body, label %{next_col_lbl}\n\n\
                 epc_{ni}_body:\n"
            );
        }
        if variant == MmqTileVariant::FewIdT64x32Sb {
            let _ = write!(
                out,
                "  %epc_{ni}_tok = udiv i32 %epc_{ni}_c, %ncols_dst\n\
                 \x20 %epc_{ni}_slot = urem i32 %epc_{ni}_c, %ncols_dst\n\
                 \x20 %epc_{ni}_tok64 = zext i32 %epc_{ni}_tok to i64\n\
                 \x20 %epc_{ni}_slot64 = zext i32 %epc_{ni}_slot to i64\n\
                 \x20 %epc_{ni}_to = mul i64 %epc_{ni}_tok64, %scdst64\n\
                 \x20 %epc_{ni}_so = mul i64 %epc_{ni}_slot64, %scd64\n\
                 \x20 %epc_{ni}_col_base = add i64 %epc_{ni}_to, %epc_{ni}_so\n"
            );
        } else {
            let _ = write!(
                out,
                "  %epc_{ni}_c64 = zext i32 %epc_{ni}_c to i64\n\
                 \x20 %epc_{ni}_co = mul i64 %epc_{ni}_c64, %scd64\n\
                 \x20 %epc_{ni}_col_base = add i64 %dst_batch, %epc_{ni}_co\n"
            );
        }

        for mi in 0..sub_m {
            let tm = mi * 16;
            if can_vec4 {
                let groups = acc_lanes / 4;
                for g in 0..groups {
                    let e_base = g * 4;
                    let off0 = tm + e_base;
                    let gp = format!("ep_{mi}_{ni}_g{g}");
                    let _ = write!(
                        out,
                        "  %{gp}_ra = add i32 %er_base, {off0}\n\
                         \x20 %{gp}_r0 = add i32 %{gp}_ra, %el_shift\n\
                         \x20 %{gp}_rlast = add i32 %{gp}_r0, 3\n\
                         \x20 %{gp}_rlok = icmp ult i32 %{gp}_rlast, %nrows_x\n\
                         \x20 %{gp}_vok = and i1 %ep_vec4_ok, %{gp}_rlok\n\
                         \x20 br i1 %{gp}_vok, label %{gp}_vec, label %{gp}_sca\n\n\
                         {gp}_vec:\n"
                    );
                    let out_vec4 = if variant.has_glu() {
                        let mut up_vals = Vec::with_capacity(4);
                        let mut gt_vals = Vec::with_capacity(4);
                        for k in 0..4u32 {
                            let e = e_base + k;
                            let _ = write!(
                                out,
                                "  %{gp}_up_{k} = extractelement <{acc_lanes} x float> %fin_up_{mi}_{ni}, i32 {e}\n\
                                 \x20 %{gp}_gt_{k} = extractelement <{acc_lanes} x float> %fin_gt_{mi}_{ni}, i32 {e}\n"
                            );
                            up_vals.push(format!("%{gp}_up_{k}"));
                            gt_vals.push(format!("%{gp}_gt_{k}"));
                        }
                        emit_mmq_glu_eval_vec4(out, &format!("{gp}_vglu"), &up_vals, &gt_vals)
                    } else if acc_lanes == 4 {
                        format!("%fin_up_{mi}_{ni}")
                    } else {
                        let _ = writeln!(
                            out,
                            "  %{gp}_v4 = shufflevector <{acc_lanes} x float> %fin_up_{mi}_{ni}, <{acc_lanes} x float> poison, <4 x i32> <i32 {e_base}, i32 {}, i32 {}, i32 {}>",
                            e_base + 1,
                            e_base + 2,
                            e_base + 3
                        );
                        format!("%{gp}_v4")
                    };
                    let _ = write!(
                        out,
                        "  %{gp}_r64 = zext i32 %{gp}_r0 to i64\n\
                         \x20 %{gp}_di = add i64 %epc_{ni}_col_base, %{gp}_r64\n\
                         \x20 %{gp}_dp = getelementptr inbounds float, ptr addrspace(1) %dst_ptr, i64 %{gp}_di\n\
                         \x20 store <4 x float> {out_vec4}, ptr addrspace(1) %{gp}_dp, align 16\n\
                         \x20 br label %{gp}_done\n\n\
                         {gp}_sca:\n"
                    );
                    for k in 0..4u32 {
                        let e = e_base + k;
                        let p = format!("ep_{mi}_{ni}_{e}");
                        let _ = write!(
                            out,
                            "  %{p}_r = add i32 %{gp}_r0, {k}\n\
                             \x20 %{p}_rok = icmp ult i32 %{p}_r, %nrows_x\n\
                             \x20 br i1 %{p}_rok, label %{p}_st, label %{p}_nx\n\n\
                             {p}_st:\n\
                             \x20 %{p}_up = extractelement <{acc_lanes} x float> %fin_up_{mi}_{ni}, i32 {e}\n"
                        );
                        let out_val = if variant.has_glu() {
                            let _ = writeln!(
                                out,
                                "  %{p}_gt = extractelement <{acc_lanes} x float> %fin_gt_{mi}_{ni}, i32 {e}"
                            );
                            emit_mmq_glu_eval(out, &p, &format!("%{p}_up"), &format!("%{p}_gt"))
                        } else {
                            format!("%{p}_up")
                        };
                        let _ = write!(
                            out,
                            "  %{p}_r64 = zext i32 %{p}_r to i64\n\
                             \x20 %{p}_di = add i64 %epc_{ni}_col_base, %{p}_r64\n"
                        );
                        if variant.is_few() {
                            let _ = write!(
                                out,
                                "  br i1 %ep_is_bf16, label %{p}_bf16_st, label %{p}_f32_st\n\n\
                                 {p}_bf16_st:\n\
                                 \x20 %{p}_bfb = bitcast float {out_val} to i32\n\
                                 \x20 %{p}_bfla = lshr i32 %{p}_bfb, 16\n\
                                 \x20 %{p}_bflsb = and i32 %{p}_bfla, 1\n\
                                 \x20 %{p}_bfra = add i32 %{p}_bfb, 32767\n\
                                 \x20 %{p}_bfr = add i32 %{p}_bfra, %{p}_bflsb\n\
                                 \x20 %{p}_bfnan = fcmp uno float {out_val}, 0.0\n\
                                 \x20 %{p}_bfq = select i1 %{p}_bfnan, i32 2143289344, i32 %{p}_bfr\n\
                                 \x20 %{p}_bfs = lshr i32 %{p}_bfq, 16\n\
                                 \x20 %{p}_bf16 = trunc i32 %{p}_bfs to i16\n\
                                 \x20 %{p}_bfdp = getelementptr inbounds i16, ptr addrspace(1) %dst_ptr, i64 %{p}_di\n\
                                 \x20 store i16 %{p}_bf16, ptr addrspace(1) %{p}_bfdp, align 2\n\
                                 \x20 br label %{p}_nx\n\n\
                                 {p}_f32_st:\n"
                            );
                        }
                        let _ = writeln!(
                            out,
                            "  %{p}_dp = getelementptr inbounds float, ptr addrspace(1) %dst_ptr, i64 %{p}_di"
                        );
                        if supports_split_k {
                            let _ = write!(
                                out,
                                "  br i1 %sk_gt1, label %{p}_sk_add, label %{p}_direct_st\n\n\
                                 {p}_sk_add:\n\
                                 \x20 %{p}_old_sk = atomicrmw fadd ptr addrspace(1) %{p}_dp, float {out_val} syncscope(\"agent\") monotonic, align 4, !amdgpu.no.fine.grained.memory !3\n\
                                 \x20 br label %{p}_nx\n\n\
                                 {p}_direct_st:\n\
                                 \x20 store float {out_val}, ptr addrspace(1) %{p}_dp, align 4\n\
                                 \x20 br label %{p}_nx\n\n\
                                 {p}_nx:\n"
                            );
                        } else {
                            let _ = write!(
                                out,
                                "  store float {out_val}, ptr addrspace(1) %{p}_dp, align 4\n\
                                 \x20 br label %{p}_nx\n\n\
                                 {p}_nx:\n"
                            );
                        }
                    }
                    let _ = write!(
                        out,
                        "  br label %{gp}_done\n\n\
                         {gp}_done:\n"
                    );
                }
            } else {
                // `Gfx11Wmma` maps accumulator lanes with row stride 2 (`2 * e + lg`).
                for e in 0..acc_lanes {
                    let p = format!("ep_{mi}_{ni}_{e}");
                    let off = tm + 2 * e;
                    let _ = write!(
                        out,
                        "  %{p}_ra = add i32 %er_base, {off}\n\
                         \x20 %{p}_r = add i32 %{p}_ra, %lg\n\
                         \x20 %{p}_rok = icmp ult i32 %{p}_r, %nrows_x\n\
                         \x20 br i1 %{p}_rok, label %{p}_st, label %{p}_nx\n\n\
                         {p}_st:\n\
                         \x20 %{p}_up = extractelement <{acc_lanes} x float> %fin_up_{mi}_{ni}, i32 {e}\n"
                    );
                    let out_val = if variant.has_glu() {
                        let _ = writeln!(
                            out,
                            "  %{p}_gt = extractelement <{acc_lanes} x float> %fin_gt_{mi}_{ni}, i32 {e}"
                        );
                        emit_mmq_glu_eval(out, &p, &format!("%{p}_up"), &format!("%{p}_gt"))
                    } else {
                        format!("%{p}_up")
                    };
                    let _ = write!(
                        out,
                        "  %{p}_r64 = zext i32 %{p}_r to i64\n\
                         \x20 %{p}_di = add i64 %epc_{ni}_col_base, %{p}_r64\n"
                    );
                    if variant.is_few() {
                        let _ = write!(
                            out,
                            "  br i1 %ep_is_bf16, label %{p}_bf16_st, label %{p}_f32_st\n\n\
                             {p}_bf16_st:\n\
                             \x20 %{p}_bfb = bitcast float {out_val} to i32\n\
                             \x20 %{p}_bfla = lshr i32 %{p}_bfb, 16\n\
                             \x20 %{p}_bflsb = and i32 %{p}_bfla, 1\n\
                             \x20 %{p}_bfra = add i32 %{p}_bfb, 32767\n\
                             \x20 %{p}_bfr = add i32 %{p}_bfra, %{p}_bflsb\n\
                             \x20 %{p}_bfnan = fcmp uno float {out_val}, 0.0\n\
                             \x20 %{p}_bfq = select i1 %{p}_bfnan, i32 2143289344, i32 %{p}_bfr\n\
                             \x20 %{p}_bfs = lshr i32 %{p}_bfq, 16\n\
                             \x20 %{p}_bf16 = trunc i32 %{p}_bfs to i16\n\
                             \x20 %{p}_bfdp = getelementptr inbounds i16, ptr addrspace(1) %dst_ptr, i64 %{p}_di\n\
                             \x20 store i16 %{p}_bf16, ptr addrspace(1) %{p}_bfdp, align 2\n\
                             \x20 br label %{p}_nx\n\n\
                             {p}_f32_st:\n"
                        );
                    }
                    let _ = write!(
                        out,
                        "  %{p}_dp = getelementptr inbounds float, ptr addrspace(1) %dst_ptr, i64 %{p}_di\n\
                         \x20 store float {out_val}, ptr addrspace(1) %{p}_dp, align 4\n\
                         \x20 br label %{p}_nx\n\n\
                         {p}_nx:\n"
                    );
                }
            }
        }
        let _ = writeln!(out, "  br label %{next_col_lbl}\n");
    }
    out.push_str("exit_ret:\n  ret void\n}\n\n");
}

struct GluConsts {
    l2e: String,
    s2pi: String,
    ga: String,
    alpha: String,
}

impl GluConsts {
    fn emit(out: &mut String, pfx: &str) -> Self {
        let log2e_bits = core::f32::consts::LOG2_E.to_bits() as i32;
        let sqrt_2_over_pi_bits = 0.797_884_6_f32.to_bits() as i32;
        let gelu_a_bits = 0.044_715_f32.to_bits() as i32;
        let oai_alpha_bits = 1.702_f32.to_bits() as i32;
        let l2e = format!("%{pfx}_l2e");
        let s2pi = format!("%{pfx}_s2pi");
        let ga = format!("%{pfx}_ga");
        let alpha = format!("%{pfx}_alpha");
        let _ = write!(
            out,
            "  {l2e} = bitcast i32 {log2e_bits} to float\n\
             \x20 {s2pi} = bitcast i32 {sqrt_2_over_pi_bits} to float\n\
             \x20 {ga} = bitcast i32 {gelu_a_bits} to float\n\
             \x20 {alpha} = bitcast i32 {oai_alpha_bits} to float\n"
        );
        Self {
            l2e,
            s2pi,
            ga,
            alpha,
        }
    }
}

fn emit_mmq_glu_op_scalar(
    out: &mut String,
    pfx: &str,
    glu_op: u32,
    up_val: &str,
    gate_val: &str,
    c: &GluConsts,
) -> String {
    let GluConsts {
        l2e,
        s2pi,
        ga,
        alpha,
    } = c;
    match glu_op {
        // SwiGLU (glu_op == 2)
        2 => {
            let _ = write!(
                out,
                "  %{pfx}_ng = fneg float {gate_val}\n\
                 \x20 %{pfx}_nge = fmul float %{pfx}_ng, {l2e}\n\
                 \x20 %{pfx}_ex = call float @llvm.exp2.f32(float %{pfx}_nge)\n\
                 \x20 %{pfx}_den = fadd float 1.0, %{pfx}_ex\n\
                 \x20 %{pfx}_silu = fdiv float {gate_val}, %{pfx}_den\n\
                 \x20 %{pfx}_res = fmul float {up_val}, %{pfx}_silu\n"
            );
        }
        // GEGLU (glu_op == 1)
        1 => {
            let _ = write!(
                out,
                "  %{pfx}_g2 = fmul float {gate_val}, {gate_val}\n\
                 \x20 %{pfx}_gag2 = call float @llvm.fma.f32(float {ga}, float %{pfx}_g2, float 1.0)\n\
                 \x20 %{pfx}_gin = fmul float {gate_val}, %{pfx}_gag2\n\
                 \x20 %{pfx}_gz = fmul float {s2pi}, %{pfx}_gin\n\
                 \x20 %{pfx}_gzc0 = call float @llvm.maxnum.f32(float %{pfx}_gz, float -16.0)\n\
                 \x20 %{pfx}_gzc = call float @llvm.minnum.f32(float %{pfx}_gzc0, float 16.0)\n\
                 \x20 %{pfx}_t2e = fmul float %{pfx}_gzc, {l2e}\n\
                 \x20 %{pfx}_t2e2 = fmul float %{pfx}_t2e, 2.0\n\
                 \x20 %{pfx}_e2z = call float @llvm.exp2.f32(float %{pfx}_t2e2)\n\
                 \x20 %{pfx}_tnum = fsub float %{pfx}_e2z, 1.0\n\
                 \x20 %{pfx}_tden = fadd float %{pfx}_e2z, 1.0\n\
                 \x20 %{pfx}_tanh = fdiv float %{pfx}_tnum, %{pfx}_tden\n\
                 \x20 %{pfx}_1pt = fadd float 1.0, %{pfx}_tanh\n\
                 \x20 %{pfx}_hg = fmul float 0.5, {gate_val}\n\
                 \x20 %{pfx}_gelu = fmul float %{pfx}_hg, %{pfx}_1pt\n\
                 \x20 %{pfx}_res = fmul float {up_val}, %{pfx}_gelu\n"
            );
        }
        // SWIGLU_OAI (glu_op == 3)
        3 => {
            let _ = write!(
                out,
                "  %{pfx}_ox = call float @llvm.minnum.f32(float {gate_val}, float 7.0)\n\
                 \x20 %{pfx}_og0 = call float @llvm.minnum.f32(float {up_val}, float 7.0)\n\
                 \x20 %{pfx}_og = call float @llvm.maxnum.f32(float %{pfx}_og0, float -7.0)\n\
                 \x20 %{pfx}_onx = fneg float %{pfx}_ox\n\
                 \x20 %{pfx}_onxa = fmul float %{pfx}_onx, {alpha}\n\
                 \x20 %{pfx}_onxe = fmul float %{pfx}_onxa, {l2e}\n\
                 \x20 %{pfx}_oex = call float @llvm.exp2.f32(float %{pfx}_onxe)\n\
                 \x20 %{pfx}_oden = fadd float 1.0, %{pfx}_oex\n\
                 \x20 %{pfx}_osig = fdiv float %{pfx}_ox, %{pfx}_oden\n\
                 \x20 %{pfx}_o1pg = fadd float 1.0, %{pfx}_og\n\
                 \x20 %{pfx}_res = fmul float %{pfx}_osig, %{pfx}_o1pg\n"
            );
        }
        // SWIGLU_CLAMP (glu_op == 6)
        6 => {
            let _ = write!(
                out,
                "  %{pfx}_nlim = fneg float %glu_limit\n\
                 \x20 %{pfx}_cg = call float @llvm.minnum.f32(float {gate_val}, float %glu_limit)\n\
                 \x20 %{pfx}_cu0 = call float @llvm.minnum.f32(float {up_val}, float %glu_limit)\n\
                 \x20 %{pfx}_cu = call float @llvm.maxnum.f32(float %{pfx}_cu0, float %{pfx}_nlim)\n\
                 \x20 %{pfx}_ncg = fneg float %{pfx}_cg\n\
                 \x20 %{pfx}_ncge = fmul float %{pfx}_ncg, {l2e}\n\
                 \x20 %{pfx}_cex = call float @llvm.exp2.f32(float %{pfx}_ncge)\n\
                 \x20 %{pfx}_cden = fadd float 1.0, %{pfx}_cex\n\
                 \x20 %{pfx}_csilu = fdiv float %{pfx}_cg, %{pfx}_cden\n\
                 \x20 %{pfx}_res = fmul float %{pfx}_csilu, %{pfx}_cu\n"
            );
        }
        // Default fallback
        _ => {
            let _ = writeln!(out, "  %{pfx}_res = fmul float {up_val}, {gate_val}");
        }
    }
    format!("%{pfx}_res")
}

fn emit_mmq_glu_eval(out: &mut String, pfx: &str, up_val: &str, gate_val: &str) -> String {
    let consts = GluConsts::emit(out, pfx);
    let _ = write!(
        out,
        "  switch i32 %glu_op, label %{pfx}_glu_def [ i32 2, label %{pfx}_glu_sw i32 1, label %{pfx}_glu_ge i32 3, label %{pfx}_glu_oa i32 6, label %{pfx}_glu_cl ]\n\n"
    );
    let mut phi_arms = Vec::with_capacity(5);
    for (op, arm) in [
        (2u32, "sw"),
        (1u32, "ge"),
        (3u32, "oa"),
        (6u32, "cl"),
        (0u32, "def"),
    ] {
        let lbl = format!("{pfx}_glu_{arm}");
        let _ = writeln!(out, "{lbl}:");
        let res = emit_mmq_glu_op_scalar(
            out,
            &format!("{pfx}_{arm}"),
            op,
            up_val,
            gate_val,
            &consts,
        );
        let _ = writeln!(out, "  br label %{pfx}_glu_done\n");
        phi_arms.push(format!("[ {res}, %{lbl} ]"));
    }
    let _ = write!(
        out,
        "{pfx}_glu_done:\n\
         \x20 %{pfx}_glu_res = phi float {}\n",
        phi_arms.join(", ")
    );
    format!("%{pfx}_glu_res")
}

fn emit_mmq_glu_eval_vec4(
    out: &mut String,
    pfx: &str,
    up_vals: &[String],
    gate_vals: &[String],
) -> String {
    let consts = GluConsts::emit(out, pfx);
    let _ = write!(
        out,
        "  switch i32 %glu_op, label %{pfx}_glu_def [ i32 2, label %{pfx}_glu_sw i32 1, label %{pfx}_glu_ge i32 3, label %{pfx}_glu_oa i32 6, label %{pfx}_glu_cl ]\n\n"
    );
    let mut phi_arms = Vec::with_capacity(5);
    for (op, arm) in [
        (2u32, "sw"),
        (1u32, "ge"),
        (3u32, "oa"),
        (6u32, "cl"),
        (0u32, "def"),
    ] {
        let lbl = format!("{pfx}_glu_{arm}");
        let _ = writeln!(out, "{lbl}:");
        let mut vec_name = "poison".to_owned();
        for k in 0..4usize {
            let res = emit_mmq_glu_op_scalar(
                out,
                &format!("{pfx}_{arm}_{k}"),
                op,
                &up_vals[k],
                &gate_vals[k],
                &consts,
            );
            let next_vec = format!("%{pfx}_{arm}_v{k}");
            let _ = writeln!(
                out,
                "  {next_vec} = insertelement <4 x float> {vec_name}, float {res}, i32 {k}"
            );
            vec_name = next_vec;
        }
        let _ = writeln!(out, "  br label %{pfx}_glu_done\n");
        phi_arms.push(format!("[ {vec_name}, %{lbl} ]"));
    }
    let _ = write!(
        out,
        "{pfx}_glu_done:\n\
         \x20 %{pfx}_glu_res = phi <4 x float> {}\n",
        phi_arms.join(", ")
    );
    format!("%{pfx}_glu_res")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::validate_llvm_ir;

    #[test]
    fn mmq_llvm_ir_validates_across_cdna_and_rdna_matrix_targets() {
        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx950,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1151,
            IsaTarget::Gfx1200,
            IsaTarget::Gfx1201,
        ] {
            let ir = emit_mmq_module_llvm_ir(target).expect("emit mmq module");
            validate_llvm_ir(&ir).unwrap_or_else(|e| panic!("LLVM IR validation failed on {target}: {e}"));
            let metas = mmq_module_kernel_metadata_list(target);
            assert_eq!(metas.len(), MMQ_KERNEL_COUNT);
            for m in &metas {
                assert!(ir.contains(&format!("@{}", m.name)));
            }
        }
        assert!(emit_mmq_module_llvm_ir(IsaTarget::Gfx1030).is_err());
    }

    #[test]
    fn ggml_mmq_symbol_parser_and_decoder_select_t64x32_t128x64_and_glu() {
        let mut args = Vec::with_capacity(30);
        let mut off = 0u32;
        let sizes = [
            8u32, 8, 8, 8, 8, 8, 8, 8, 4, 4, 8, 8, 12, 4, 4, 4, 4, 4, 12, 12, 4, 4, 4, 12, 12, 4, 4,
            4, 12, 12,
        ];
        for (i, sz) in sizes.iter().enumerate() {
            let align = (*sz).min(8);
            off = (off + align - 1) & !(align - 1);
            args.push(KernelArgMetadata {
                name: format!("a{i}"),
                size: *sz,
                offset: off,
                value_kind: if *sz == 8 {
                    ValueKind::GlobalBuffer
                } else {
                    ValueKind::ByValue
                },
            });
            off += sz;
        }
        let meta = KernelMetadata {
            symbol: "mmq.kd".to_owned(),
            name: "_Z9mul_mat_qIL9ggml_type2ELi64ELb0EL9ggml_prec0ELb0ELb1EL14mmq_iter_order0EEvPKcS3_PKiS6_PK25ggml_cuda_mm_id_tile_specPfSB_PKf11ggml_glu_opfff".to_owned(),
            kernarg_segment_size: off,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 256,
            args: args.clone(),
        };
        let parsed = parse_ggml_mmq_symbol(&meta.name, &meta).expect("parse unfused Q4_0 mmq");
        assert_eq!(parsed.qtype, GgmlMmQuantType::Q4_0);
        assert_eq!(parsed.upstream_j, 64);
        assert!(!parsed.has_fusion);

        let mut ka = vec![0u8; off as usize];
        let wr_u64 = |ka: &mut [u8], idx: usize, val: u64| {
            let o = args[idx].offset as usize;
            ka[o..o + 8].copy_from_slice(&val.to_le_bytes());
        };
        let wr_u32 = |ka: &mut [u8], idx: usize, val: u32| {
            let o = args[idx].offset as usize;
            ka[o..o + 4].copy_from_slice(&val.to_le_bytes());
        };
        let wr_u3 = |ka: &mut [u8], idx: usize, val: u32| {
            let o = args[idx].offset as usize + 8;
            ka[o..o + 4].copy_from_slice(&val.to_le_bytes());
        };
        wr_u64(&mut ka, 0, 0x1000_0000);
        wr_u64(&mut ka, 2, 0x2000_0000);
        wr_u64(&mut ka, 5, 0x3000_0000);
        wr_u64(&mut ka, 6, 0x4000_0000); // tmp_fixup
        wr_u3(&mut ka, 12, 112); // 112 * 32 = 3584
        wr_u32(&mut ka, 13, 3584);
        wr_u32(&mut ka, 14, 128);
        wr_u32(&mut ka, 15, 112);
        wr_u32(&mut ka, 16, 128);
        wr_u32(&mut ka, 17, 3584);
        wr_u3(&mut ka, 18, 1);
        wr_u3(&mut ka, 19, 1);
        wr_u3(&mut ka, 23, 1);
        wr_u3(&mut ka, 24, 1);
        let dec = decode_ggml_mmq_launch(parsed, &meta, &ka).expect("decode pp128");
        assert_eq!(dec.variant, MmqTileVariant::T64x32);
        assert_eq!(dec.grid_dim, [56, 4, 1]);
        assert_eq!(dec.split_k, 1);
        assert_eq!(dec.tmp_fixup_ptr, 0x4000_0000);

        let prev_t64_sb = std::env::var("AMDA_MMQ_T64_SB").ok();
        std::env::remove_var("AMDA_MMQ_T64_SB");
        let prev_sk_min = std::env::var("AMDA_MMQ_SPLITK_MIN_CHUNKS").ok();
        std::env::remove_var("AMDA_MMQ_SPLITK_MIN_CHUNKS");
        // With default `AMDA_MMQ_SPLITK_MIN_CHUNKS=16`, `n_chunks = 28` (`base_ctas = 112 < 228`) splits 3-way.
        // Single-buffered `T64x32Sb`/`T64x64Sb` are opt-in (`AMDA_MMQ_T64_SB=1`) after MI300X A/B (`v30`).
        let dec_cdna =
            decode_ggml_mmq_launch_for_target(parsed, &meta, &ka, 304, true).expect("decode cdna pp128");
        assert_eq!(dec_cdna.variant, MmqTileVariant::T64x64);
        assert_eq!(dec_cdna.split_k, 3);
        assert_eq!(dec_cdna.grid_dim, [56, 2, 3]);
        assert_eq!(dec_cdna.dst_clear_words, 3584 * 128);

        // `AMDA_MMQ_SPLITK_MIN_CHUNKS=64` restores legacy Split-K floor (`split_k = 1` for `n_chunks = 28`).
        std::env::set_var("AMDA_MMQ_SPLITK_MIN_CHUNKS", "64");
        let dec_cdna_old_floor =
            decode_ggml_mmq_launch_for_target(parsed, &meta, &ka, 304, true).expect("decode cdna pp128 old floor");
        assert_eq!(dec_cdna_old_floor.variant, MmqTileVariant::T64x64);
        assert_eq!(dec_cdna_old_floor.split_k, 1);
        assert_eq!(dec_cdna_old_floor.grid_dim, [56, 2, 1]);
        assert_eq!(dec_cdna_old_floor.dst_clear_words, 0);
        std::env::remove_var("AMDA_MMQ_SPLITK_MIN_CHUNKS");

        // Underfilled Qwen4-35B-A3B pp512 dense shapes (`[8,8,1]` and `[1,16,1]`) now trigger Split-K.
        let mut sk_ka = ka.clone();
        wr_u32(&mut sk_ka, 13, 512);
        wr_u32(&mut sk_ka, 17, 512);
        wr_u32(&mut sk_ka, 14, 512);
        wr_u32(&mut sk_ka, 16, 512);
        wr_u3(&mut sk_ka, 12, 64); // n_chunks = 16 -> cap = 16/8 = 2
        wr_u32(&mut sk_ka, 15, 64);
        let dec_8x8_16 =
            decode_ggml_mmq_launch_for_target(parsed, &meta, &sk_ka, 304, true).expect("decode [8,8] nch=16");
        assert_eq!(dec_8x8_16.variant, MmqTileVariant::T64x64);
        assert_eq!(dec_8x8_16.split_k, 2);
        assert_eq!(dec_8x8_16.grid_dim, [8, 8, 2]);
        assert_eq!(dec_8x8_16.dst_clear_words, 512 * 512);

        wr_u3(&mut sk_ka, 12, 128); // n_chunks = 32 -> cap = 32/8 = 4
        wr_u32(&mut sk_ka, 15, 128);
        let dec_8x8_32 =
            decode_ggml_mmq_launch_for_target(parsed, &meta, &sk_ka, 304, true).expect("decode [8,8] nch=32");
        assert_eq!(dec_8x8_32.variant, MmqTileVariant::T64x64);
        assert_eq!(dec_8x8_32.split_k, 4);
        assert_eq!(dec_8x8_32.grid_dim, [8, 8, 4]);

        wr_u32(&mut sk_ka, 13, 64);
        wr_u32(&mut sk_ka, 17, 64);
        let dec_1x16_32 =
            decode_ggml_mmq_launch_for_target(parsed, &meta, &sk_ka, 304, true).expect("decode [1,16] nch=32");
        assert_eq!(dec_1x16_32.variant, MmqTileVariant::T64x32);
        assert_eq!(dec_1x16_32.split_k, 4);
        assert_eq!(dec_1x16_32.grid_dim, [1, 16, 4]);
        assert_eq!(dec_1x16_32.dst_clear_words, 512 * 64);

        // `AMDA_MMQ_T64_SB=1` opts into single-buffered `T64x32Sb`/`T64x64Sb`.
        std::env::set_var("AMDA_MMQ_T64_SB", "1");
        let dec_1x16_sb =
            decode_ggml_mmq_launch_for_target(parsed, &meta, &sk_ka, 304, true).expect("decode [1,16] sb");
        assert_eq!(dec_1x16_sb.variant, MmqTileVariant::T64x32Sb);
        wr_u32(&mut sk_ka, 13, 512);
        wr_u32(&mut sk_ka, 17, 512);
        let dec_8x8_sb =
            decode_ggml_mmq_launch_for_target(parsed, &meta, &sk_ka, 304, true).expect("decode [8,8] sb");
        assert_eq!(dec_8x8_sb.variant, MmqTileVariant::T64x64Sb);
        std::env::remove_var("AMDA_MMQ_T64_SB");
        wr_u32(&mut sk_ka, 13, 64);
        wr_u32(&mut sk_ka, 17, 64);

        // Very small K (`n_chunks = 12`) stays `split_k = 1` even when override is lowered.
        wr_u3(&mut sk_ka, 12, 48); // n_chunks = 12 -> 12/8 = 1
        wr_u32(&mut sk_ka, 15, 48);
        std::env::set_var("AMDA_MMQ_SPLITK_MIN_CHUNKS", "8");
        let dec_1x16_12 =
            decode_ggml_mmq_launch_for_target(parsed, &meta, &sk_ka, 304, true).expect("decode [1,16] nch=12");
        assert_eq!(dec_1x16_12.split_k, 1);
        match prev_sk_min {
            Some(v) => std::env::set_var("AMDA_MMQ_SPLITK_MIN_CHUNKS", v),
            None => std::env::remove_var("AMDA_MMQ_SPLITK_MIN_CHUNKS"),
        }

        // Deep K projection (Down: 3584 x 128 x 18944 -> k_blocks_x = 592) triggers Split-K on CDNA (`112 < 228`).
        wr_u3(&mut ka, 12, 592);
        wr_u32(&mut ka, 15, 592);
        let dec_cdna_sk =
            decode_ggml_mmq_launch_for_target(parsed, &meta, &ka, 304, true).expect("decode cdna down pp128");
        assert_eq!(dec_cdna_sk.variant, MmqTileVariant::T64x64);
        assert_eq!(dec_cdna_sk.split_k, 4);
        assert_eq!(dec_cdna_sk.grid_dim, [56, 2, 4]);
        assert_eq!(dec_cdna_sk.dst_clear_words, 3584 * 128);

        wr_u3(&mut ka, 12, 112);
        wr_u32(&mut ka, 15, 112);
        wr_u32(&mut ka, 14, 512);
        wr_u32(&mut ka, 16, 512);
        let dec512 = decode_ggml_mmq_launch(parsed, &meta, &ka).expect("decode pp512");
        assert_eq!(dec512.variant, MmqTileVariant::T128x64);
        assert_eq!(dec512.grid_dim, [28, 8, 1]);

        let dec512_cdna =
            decode_ggml_mmq_launch_for_target(parsed, &meta, &ka, 304, true).expect("decode cdna pp512");
        assert_eq!(dec512_cdna.variant, MmqTileVariant::T64x64);
        assert_eq!(dec512_cdna.split_k, 1);
        assert_eq!(dec512_cdna.grid_dim, [56, 8, 1]);

        // Deep K Down on pp512 (`448 >= 228` CTAs) avoids `atomicrmw` Split-K contention (`split_k = 1`).
        wr_u3(&mut ka, 12, 592);
        wr_u32(&mut ka, 15, 592);
        let dec512_down =
            decode_ggml_mmq_launch_for_target(parsed, &meta, &ka, 304, true).expect("decode cdna down pp512");
        assert_eq!(dec512_down.variant, MmqTileVariant::T64x64);
        assert_eq!(dec512_down.split_k, 1);
        assert_eq!(dec512_down.grid_dim, [56, 8, 1]);
        match prev_t64_sb {
            Some(v) => std::env::set_var("AMDA_MMQ_T64_SB", v),
            None => std::env::remove_var("AMDA_MMQ_T64_SB"),
        }
        wr_u3(&mut ka, 12, 112);
        wr_u32(&mut ka, 15, 112);

        // Tall MLP Gate/Up on CDNA pp512 (`nrows_x = 18944`) selects single-buffered `T128x64Sb`
        // by default (`61,440 → 30,720 B` LDS = 2 WGs/CU) and `T128x64` when `AMDA_MMQ_DENSE_SB=0`.
        wr_u32(&mut ka, 13, 18944);
        wr_u32(&mut ka, 17, 18944);
        let prev_dense_sb = std::env::var("AMDA_MMQ_DENSE_SB").ok();
        std::env::remove_var("AMDA_MMQ_DENSE_SB");
        let dec512_mlp = decode_ggml_mmq_launch_for_target(parsed, &meta, &ka, 304, true)
            .expect("decode cdna mlp pp512");
        assert_eq!(dec512_mlp.variant, MmqTileVariant::T128x64Sb);
        assert_eq!(dec512_mlp.grid_dim, [148, 8, 1]);
        std::env::set_var("AMDA_MMQ_DENSE_SB", "0");
        let dec512_mlp_db = decode_ggml_mmq_launch_for_target(parsed, &meta, &ka, 304, true)
            .expect("decode cdna mlp pp512 db");
        assert_eq!(dec512_mlp_db.variant, MmqTileVariant::T128x64);
        assert_eq!(dec512_mlp_db.grid_dim, [148, 8, 1]);
        match prev_dense_sb {
            Some(v) => std::env::set_var("AMDA_MMQ_DENSE_SB", v),
            None => std::env::remove_var("AMDA_MMQ_DENSE_SB"),
        }
        assert_eq!(
            MmqTileVariant::T128x64.total_lds_bytes(MmqArch::CdnaMfma, GgmlMmQuantType::Q8_0),
            61_440
        );
        assert_eq!(
            MmqTileVariant::T128x64Sb.total_lds_bytes(MmqArch::CdnaMfma, GgmlMmQuantType::Q8_0),
            30_720
        );
        assert_eq!(
            MmqTileVariant::T128x64Sb.total_lds_bytes(MmqArch::CdnaMfma, GgmlMmQuantType::Q4_0),
            30_720
        );
        assert_eq!(
            MmqTileVariant::T128x64Sb.total_lds_bytes(MmqArch::CdnaMfma, GgmlMmQuantType::Iq4Xs),
            30_720
        );
        assert_eq!(
            MmqTileVariant::T128x64Sb.total_lds_bytes(MmqArch::CdnaMfma, GgmlMmQuantType::Q6K),
            32_768
        );
        assert!(!MmqTileVariant::T128x64Sb.uses_double_buffer(MmqArch::CdnaMfma, GgmlMmQuantType::Q8_0));

        // MoE `mul_mat_q` (`ids_dst != 0 && tile_spec != 0`, Q8_0, upstream_j = 16) selects `IdT64x32Sb` by default on CDNA.
        let moe_name = "_Z9mul_mat_qIL9ggml_type8ELi16ELb0EL9ggml_prec30ELb0ELb0EL14mmq_iter_order0EEvPKcS3_PKiS6_PK25ggml_cuda_mm_id_tile_specPfSB_PKf11ggml_glu_opfff";
        let moe_parsed = parse_ggml_mmq_symbol(moe_name, &meta).expect("parse moe mmq");
        let mut moe_ka = ka.clone();
        wr_u64(&mut moe_ka, 3, 0xCAFE_0000);
        wr_u64(&mut moe_ka, 4, 0xBEEF_0000);
        wr_u64(&mut moe_ka, 6, 0);
        wr_u32(&mut moe_ka, 13, 2048);
        wr_u32(&mut moe_ka, 17, 2048);
        wr_u3(&mut moe_ka, 28, 12);
        let prev_id_db = std::env::var("AMDA_MMQ_MOE_ID_DB").ok();
        std::env::remove_var("AMDA_MMQ_MOE_ID_DB");
        let dec_moe = decode_ggml_mmq_launch_for_target(moe_parsed, &meta, &moe_ka, 304, true)
            .expect("decode moe mmq");
        assert!(dec_moe.is_moe);
        assert_eq!(dec_moe.variant, MmqTileVariant::IdT64x32Sb);
        assert_eq!(dec_moe.grid_dim, [32, 12, 1]);
        std::env::set_var("AMDA_MMQ_MOE_ID_DB", "1");
        let dec_moe_db = decode_ggml_mmq_launch_for_target(moe_parsed, &meta, &moe_ka, 304, true)
            .expect("decode moe mmq db");
        assert_eq!(dec_moe_db.variant, MmqTileVariant::IdT64x32);
        std::env::set_var("AMDA_MMQ_MOE_ID_DB", "0");
        let dec_moe_sb = decode_ggml_mmq_launch_for_target(moe_parsed, &meta, &moe_ka, 304, true)
            .expect("decode moe mmq sb");
        assert_eq!(dec_moe_sb.variant, MmqTileVariant::IdT64x32Sb);
        let dec_moe_rdna = decode_ggml_mmq_launch_for_target(moe_parsed, &meta, &moe_ka, 64, false)
            .expect("decode moe mmq rdna");
        assert_eq!(dec_moe_rdna.variant, MmqTileVariant::IdT64x32);
        match prev_id_db {
            Some(v) => std::env::set_var("AMDA_MMQ_MOE_ID_DB", v),
            None => std::env::remove_var("AMDA_MMQ_MOE_ID_DB"),
        }
        assert_eq!(
            u64::from_le_bytes(dec_moe.kernarg[104..112].try_into().unwrap()),
            0xCAFE_0000
        );
        assert_eq!(
            u64::from_le_bytes(dec_moe.kernarg[112..120].try_into().unwrap()),
            0xBEEF_0000
        );
        assert_eq!(
            u32::from_le_bytes(dec_moe.kernarg[120..124].try_into().unwrap()),
            1
        );
        // `n_experts = 1 * 1 = 1 < 2`, so coalescing is safely disabled (`_moe_pad = 0`).
        assert_eq!(
            u32::from_le_bytes(dec_moe.kernarg[124..128].try_into().unwrap()),
            0
        );

        // Realistic Qwen4-35B-A3B pp512 MoE launch (`n_experts = 256`, `n_slots = 4096`, `n_seams = 256`, `ntj_arg = 512`).
        let mut q4_moe_ka = moe_ka.clone();
        wr_u32(&mut q4_moe_ka, 14, 4096); // ncols_dst
        wr_u32(&mut q4_moe_ka, 16, 4096); // ncols_y
        wr_u3(&mut q4_moe_ka, 18, 32);    // channel_ratio
        wr_u3(&mut q4_moe_ka, 19, 8);     // nchannels_y -> 32 * 8 = 256 experts
        wr_u3(&mut q4_moe_ka, 28, 512);   // ntj_arg = n_seams(256) + n_experts(256)
        let prev_coal = std::env::var("AMDA_MMQ_MOE_COALESCE").ok();
        std::env::remove_var("AMDA_MMQ_MOE_COALESCE");
        let dec_q4_coal =
            decode_ggml_mmq_launch_for_target(moe_parsed, &meta, &q4_moe_ka, 304, true)
                .expect("decode qwen4 moe coalesce");
        assert_eq!(
            u32::from_le_bytes(dec_q4_coal.kernarg[124..128].try_into().unwrap()),
            256
        );
        std::env::set_var("AMDA_MMQ_MOE_COALESCE", "0");
        let dec_q4_noc =
            decode_ggml_mmq_launch_for_target(moe_parsed, &meta, &q4_moe_ka, 304, true)
                .expect("decode qwen4 moe no coalesce");
        assert_eq!(
            u32::from_le_bytes(dec_q4_noc.kernarg[124..128].try_into().unwrap()),
            0
        );
        // Real b13146 `mul_mat_id` ABI passes `channel_ratio = 1, nchannels_y = 1, ncols_y = n_slots = 4096, ntj = 512`.
        // `n_seams = ncols_y.div_ceil(16) = 256` must STILL coalesce cleanly!
        std::env::remove_var("AMDA_MMQ_MOE_COALESCE");
        let mut real_b13146_ka = q4_moe_ka.clone();
        wr_u3(&mut real_b13146_ka, 18, 1);
        wr_u3(&mut real_b13146_ka, 19, 1);
        let dec_real =
            decode_ggml_mmq_launch_for_target(moe_parsed, &meta, &real_b13146_ka, 304, true)
                .expect("decode real b13146 moe coalesce");
        assert_eq!(
            u32::from_le_bytes(dec_real.kernarg[124..128].try_into().unwrap()),
            256
        );
        // `ntj <= n_seams + 1` (insufficient expert entries) rejects safely to `0`.
        let mut bad_ntj_ka = real_b13146_ka.clone();
        wr_u3(&mut bad_ntj_ka, 28, 257);
        let dec_bad_ntj =
            decode_ggml_mmq_launch_for_target(moe_parsed, &meta, &bad_ntj_ka, 304, true)
                .expect("decode bad ntj moe");
        assert_eq!(
            u32::from_le_bytes(dec_bad_ntj.kernarg[124..128].try_into().unwrap()),
            0
        );
        match prev_coal {
            Some(v) => std::env::set_var("AMDA_MMQ_MOE_COALESCE", v),
            None => std::env::remove_var("AMDA_MMQ_MOE_COALESCE"),
        }

        // Fused MoE GLU `mul_mat_q` (`has_fusion=true`, `x_gate != 0`, `ids_dst != 0`, `tile_spec != 0`, `glu_op=2`).
        let moe_glu_name = "_Z9mul_mat_qIL9ggml_type8ELi16ELb0EL9ggml_prec30ELb1ELb0EL14mmq_iter_order0EEvPKcS4_PKiS6_PK25ggml_cuda_mm_id_tile_specPfSA_PKf11ggml_glu_opfSC_SC_5uint3iiiiiSE_SE_iiiSE_SE_iiiSE_SE_";
        let moe_glu_parsed = parse_ggml_mmq_symbol(moe_glu_name, &meta).expect("parse moe glu mmq");
        assert!(moe_glu_parsed.has_fusion);
        assert_eq!(moe_glu_parsed.qtype, GgmlMmQuantType::Q8_0);
        assert_eq!(moe_glu_parsed.upstream_j, 16);
        let mut moe_glu_ka = moe_ka.clone();
        wr_u64(&mut moe_glu_ka, 1, 0x1111_0000); // x_gate_ptr
        wr_u32(&mut moe_glu_ka, 8, 2); // GGML_GLU_OP_SWIGLU
        wr_u32(&mut moe_glu_ka, 9, 0.0f32.to_bits());
        let prev_db = std::env::var("AMDA_MMQ_MOE_GLU_DB").ok();
        std::env::remove_var("AMDA_MMQ_MOE_GLU_DB");
        let dec_moe_glu =
            decode_ggml_mmq_launch_for_target(moe_glu_parsed, &meta, &moe_glu_ka, 304, true)
                .expect("decode moe glu mmq");
        assert!(dec_moe_glu.is_moe);
        assert_eq!(dec_moe_glu.variant, MmqTileVariant::IdGluT64x32Sb);
        assert_eq!(dec_moe_glu.x_gate_ptr, 0x1111_0000);
        assert_eq!(dec_moe_glu.grid_dim, [32, 12, 1]);
        assert_eq!(dec_moe_glu.split_k, 1);
        assert_eq!(
            u64::from_le_bytes(dec_moe_glu.kernarg[8..16].try_into().unwrap()),
            0x1111_0000
        );
        assert_eq!(
            u32::from_le_bytes(dec_moe_glu.kernarg[96..100].try_into().unwrap()),
            2
        );
        assert_eq!(
            u64::from_le_bytes(dec_moe_glu.kernarg[104..112].try_into().unwrap()),
            0xCAFE_0000
        );
        assert_eq!(
            u64::from_le_bytes(dec_moe_glu.kernarg[112..120].try_into().unwrap()),
            0xBEEF_0000
        );
        assert_eq!(
            u32::from_le_bytes(dec_moe_glu.kernarg[120..124].try_into().unwrap()),
            1
        );

        // `AMDA_MMQ_MOE_GLU_DB=1` selects double-buffered `IdGluT64x32`; `=0` selects single-buffered.
        std::env::set_var("AMDA_MMQ_MOE_GLU_DB", "1");
        let dec_moe_glu_db =
            decode_ggml_mmq_launch_for_target(moe_glu_parsed, &meta, &moe_glu_ka, 304, true)
                .expect("decode moe glu db");
        assert_eq!(dec_moe_glu_db.variant, MmqTileVariant::IdGluT64x32);
        std::env::set_var("AMDA_MMQ_MOE_GLU_DB", "0");
        let dec_moe_glu_sb =
            decode_ggml_mmq_launch_for_target(moe_glu_parsed, &meta, &moe_glu_ka, 304, true)
                .expect("decode moe glu sb");
        assert_eq!(dec_moe_glu_sb.variant, MmqTileVariant::IdGluT64x32Sb);
        // Non-CDNA targets keep `IdGluT64x32` (already single-buffered).
        let dec_moe_glu_rdna =
            decode_ggml_mmq_launch_for_target(moe_glu_parsed, &meta, &moe_glu_ka, 64, false)
                .expect("decode moe glu rdna");
        assert_eq!(dec_moe_glu_rdna.variant, MmqTileVariant::IdGluT64x32);

        // J=64 fused MoE GLU uses `IdGluT64x32Sb` by default with `moe_sub_j = 2`.
        let mut moe_glu64_parsed = moe_glu_parsed;
        moe_glu64_parsed.upstream_j = 64;
        let dec_moe_glu64 =
            decode_ggml_mmq_launch_for_target(moe_glu64_parsed, &meta, &moe_glu_ka, 304, true)
                .expect("decode moe glu J=64");
        assert_eq!(dec_moe_glu64.variant, MmqTileVariant::IdGluT64x32Sb);
        assert_eq!(dec_moe_glu64.grid_dim, [32, 24, 1]);
        assert_eq!(
            u32::from_le_bytes(dec_moe_glu64.kernarg[120..124].try_into().unwrap()),
            2
        );
        match prev_db {
            Some(v) => std::env::set_var("AMDA_MMQ_MOE_GLU_DB", v),
            None => std::env::remove_var("AMDA_MMQ_MOE_GLU_DB"),
        }

        // Missing x_gate_ptr or unsupported glu_op or non-zero bias/scale pointers reject cleanly.
        let mut bad_ka = moe_glu_ka.clone();
        wr_u64(&mut bad_ka, 1, 0);
        assert!(decode_ggml_mmq_launch_for_target(moe_glu_parsed, &meta, &bad_ka, 304, true).is_none());
        let mut bad_op = moe_glu_ka.clone();
        wr_u32(&mut bad_op, 8, 99);
        assert!(decode_ggml_mmq_launch_for_target(moe_glu_parsed, &meta, &bad_op, 304, true).is_none());
        let mut bad_scale = moe_glu_ka.clone();
        wr_u64(&mut bad_scale, 7, 0xDEAD_0000);
        assert!(decode_ggml_mmq_launch_for_target(moe_glu_parsed, &meta, &bad_scale, 304, true).is_none());

        // `AMDA_MMQ_MOE_GLU=0` override falls back cleanly.
        std::env::set_var("AMDA_MMQ_MOE_GLU", "0");
        let disabled = decode_ggml_mmq_launch_for_target(moe_glu_parsed, &meta, &moe_glu_ka, 304, true);
        std::env::remove_var("AMDA_MMQ_MOE_GLU");
        assert!(disabled.is_none());

        // Verify LDS bounds for `IdGluT64x32` across all 7 quant types on CDNA3.
        for qt in GgmlMmQuantType::MMQ_ALL {
            let total = MmqTileVariant::IdGluT64x32.total_lds_bytes(MmqArch::CdnaMfma, qt);
            assert!(
                total <= 65536,
                "IdGluT64x32 {qt:?} LDS {total} exceeds 64 KiB"
            );
            if qt == GgmlMmQuantType::Q6K {
                assert!(!MmqTileVariant::IdGluT64x32.uses_double_buffer(MmqArch::CdnaMfma, qt));
            } else {
                assert!(
                    MmqTileVariant::IdGluT64x32.uses_double_buffer(MmqArch::CdnaMfma, qt),
                    "expected double buffer for IdGluT64x32 {qt:?}"
                );
            }
        }
        assert_eq!(
            MmqTileVariant::IdGluT64x32.total_lds_bytes(MmqArch::CdnaMfma, GgmlMmQuantType::Q8_0),
            51_328
        );
        // Verify single-buffered `IdGluT64x32Sb` fits 2 WGs/CU (<= 32 KiB/WG) across all 7 quant types.
        for qt in GgmlMmQuantType::MMQ_ALL {
            let total = MmqTileVariant::IdGluT64x32Sb.total_lds_bytes(MmqArch::CdnaMfma, qt);
            assert!(
                !MmqTileVariant::IdGluT64x32Sb.uses_double_buffer(MmqArch::CdnaMfma, qt),
                "expected single buffer for IdGluT64x32Sb {qt:?}"
            );
            assert!(
                total <= 32_768,
                "IdGluT64x32Sb {qt:?} LDS {total} exceeds 32 KiB (2 WGs/CU budget)"
            );
        }
        assert_eq!(
            MmqTileVariant::IdGluT64x32Sb.total_lds_bytes(MmqArch::CdnaMfma, GgmlMmQuantType::Q8_0),
            25_728
        );
        // Verify single-buffered `IdT64x32Sb` fits 3-4 WGs/CU (`15,488 B` on Q8_0/Q4_0/IQ4_XS, <= 17,024 B on all 7).
        for qt in GgmlMmQuantType::MMQ_ALL {
            let total = MmqTileVariant::IdT64x32Sb.total_lds_bytes(MmqArch::CdnaMfma, qt);
            assert!(
                !MmqTileVariant::IdT64x32Sb.uses_double_buffer(MmqArch::CdnaMfma, qt),
                "expected single buffer for IdT64x32Sb {qt:?}"
            );
            assert!(
                total <= 32_768,
                "IdT64x32Sb {qt:?} LDS {total} exceeds 32 KiB"
            );
        }
        assert_eq!(
            MmqTileVariant::IdT64x32Sb.total_lds_bytes(MmqArch::CdnaMfma, GgmlMmQuantType::Q8_0),
            15_488
        );
        assert_eq!(
            MmqTileVariant::IdT64x32Sb.total_lds_bytes(MmqArch::CdnaMfma, GgmlMmQuantType::Q4_0),
            15_488
        );
        assert_eq!(
            MmqTileVariant::IdT64x32Sb.total_lds_bytes(MmqArch::CdnaMfma, GgmlMmQuantType::Iq4Xs),
            15_488
        );
        // Verify single-buffered dense `T64x32Sb` and `T64x64Sb` stay strictly `<= 32,768 B` across all 7 quant types.
        for qt in GgmlMmQuantType::MMQ_ALL {
            for (v, expected_db) in [
                (MmqTileVariant::T64x32Sb, MmqTileVariant::T64x32),
                (MmqTileVariant::T64x64Sb, MmqTileVariant::T64x64),
            ] {
                let total = v.total_lds_bytes(MmqArch::CdnaMfma, qt);
                assert!(
                    !v.uses_double_buffer(MmqArch::CdnaMfma, qt),
                    "expected single buffer for {v:?} {qt:?}"
                );
                assert!(
                    expected_db.uses_double_buffer(MmqArch::CdnaMfma, qt),
                    "expected double buffer for {expected_db:?} {qt:?}"
                );
                assert!(
                    total <= 32_768,
                    "{v:?} {qt:?} LDS {total} exceeds 32 KiB"
                );
                assert_eq!(
                    total * 2,
                    expected_db.total_lds_bytes(MmqArch::CdnaMfma, qt),
                    "{v:?} {qt:?} LDS should be exactly half of {expected_db:?}"
                );
            }
        }
        assert_eq!(
            MmqTileVariant::T64x32Sb.total_lds_bytes(MmqArch::CdnaMfma, GgmlMmQuantType::Q8_0),
            15_360
        );
        assert_eq!(
            MmqTileVariant::T64x32Sb.total_lds_bytes(MmqArch::CdnaMfma, GgmlMmQuantType::Q4_0),
            15_360
        );
        assert_eq!(
            MmqTileVariant::T64x32Sb.total_lds_bytes(MmqArch::CdnaMfma, GgmlMmQuantType::Q4_1),
            16_896
        );
        assert_eq!(
            MmqTileVariant::T64x32Sb.total_lds_bytes(MmqArch::CdnaMfma, GgmlMmQuantType::Q4K),
            16_896
        );
        assert_eq!(
            MmqTileVariant::T64x32Sb.total_lds_bytes(MmqArch::CdnaMfma, GgmlMmQuantType::Q5K),
            16_896
        );
        assert_eq!(
            MmqTileVariant::T64x32Sb.total_lds_bytes(MmqArch::CdnaMfma, GgmlMmQuantType::Q6K),
            16_384
        );
        assert_eq!(
            MmqTileVariant::T64x32Sb.total_lds_bytes(MmqArch::CdnaMfma, GgmlMmQuantType::Iq4Xs),
            15_360
        );
        assert_eq!(
            MmqTileVariant::T64x64Sb.total_lds_bytes(MmqArch::CdnaMfma, GgmlMmQuantType::Q8_0),
            20_480
        );
        assert_eq!(
            MmqTileVariant::T64x64Sb.total_lds_bytes(MmqArch::CdnaMfma, GgmlMmQuantType::Q4_0),
            20_480
        );
        assert_eq!(
            MmqTileVariant::T64x64Sb.total_lds_bytes(MmqArch::CdnaMfma, GgmlMmQuantType::Q4_1),
            22_528
        );
        assert_eq!(
            MmqTileVariant::T64x64Sb.total_lds_bytes(MmqArch::CdnaMfma, GgmlMmQuantType::Q4K),
            22_528
        );
        assert_eq!(
            MmqTileVariant::T64x64Sb.total_lds_bytes(MmqArch::CdnaMfma, GgmlMmQuantType::Q5K),
            22_528
        );
        assert_eq!(
            MmqTileVariant::T64x64Sb.total_lds_bytes(MmqArch::CdnaMfma, GgmlMmQuantType::Q6K),
            21_504
        );
        assert_eq!(
            MmqTileVariant::T64x64Sb.total_lds_bytes(MmqArch::CdnaMfma, GgmlMmQuantType::Iq4Xs),
            20_480
        );
    }

    #[test]
    fn mmq_ir_emits_sb_waves_per_eu_switch_glu_hoisted_ids_and_vec4_store() {
        let ir = emit_mmq_module_llvm_ir(IsaTarget::Gfx942).expect("emit gfx942 mmq");
        validate_llvm_ir(&ir).expect("validate gfx942 mmq");
        assert!(ir.contains("\"amdgpu-waves-per-eu\"=\"2,4\""));
        assert!(ir.contains(
            "define amdgpu_kernel void @amda_ggml_mmq_id_glu_t64x32_sb_q8_0("
        ));
        assert!(ir.contains("switch i32 %glu_op, label %"));
        assert!(ir.contains("store <4 x float>"));
        // Verify `lds_ids` is hoisted to once per column (1 load in `id_glu_t64x32_sb_q8_0`, 2 in `id_t64x64_q8_0`).
        let count_lds_id_loads = |kname: &str| {
            let start = ir.find(&format!("define amdgpu_kernel void @{kname}(")).unwrap();
            let rest = &ir[start..];
            let end = rest.find("\nexit_ret:\n  ret void\n}").unwrap();
            let body = &rest[..end];
            body.matches(&format!("@{kname}.lds_ids, i32 %epc_")).count()
        };
        assert_eq!(count_lds_id_loads("amda_ggml_mmq_id_glu_t64x32_sb_q8_0"), 1);
        assert_eq!(count_lds_id_loads("amda_ggml_mmq_id_glu_t64x32_q8_0"), 1);
        assert_eq!(count_lds_id_loads("amda_ggml_mmq_id_t64x32_sb_q8_0"), 1);
        assert_eq!(count_lds_id_loads("amda_ggml_mmq_id_t64x32_q8_0"), 1);
        assert_eq!(count_lds_id_loads("amda_ggml_mmq_id_t64x64_q8_0"), 2);
        // Verify `IdT64x32Sb`, `IdGluT64x32Sb` and `T128x64Sb` Q8_0 use attribute `#4` (`waves-per-eu=2,4`),
        // while `T128x64Sb` Q6K keeps `#3` (`waves-per-eu=1,2`).
        let id_sb_sig = ir
            .lines()
            .find(|l| l.starts_with("define amdgpu_kernel void @amda_ggml_mmq_id_t64x32_sb_q8_0("))
            .expect("id sb sig");
        assert!(id_sb_sig.ends_with("#4 {"), "unexpected id sb attr: {id_sb_sig}");
        let sb_sig = ir
            .lines()
            .find(|l| l.starts_with("define amdgpu_kernel void @amda_ggml_mmq_id_glu_t64x32_sb_q8_0("))
            .expect("sb sig");
        assert!(sb_sig.ends_with("#4 {"), "unexpected sb attr: {sb_sig}");
        let d_sb_sig = ir
            .lines()
            .find(|l| l.starts_with("define amdgpu_kernel void @amda_ggml_mmq_t128x64_sb_q8_0("))
            .expect("dense sb sig");
        assert!(d_sb_sig.ends_with("#4 {"), "unexpected dense sb attr: {d_sb_sig}");
        let d_sb_q6_sig = ir
            .lines()
            .find(|l| l.starts_with("define amdgpu_kernel void @amda_ggml_mmq_t128x64_sb_q6_k("))
            .expect("dense sb q6k sig");
        assert!(d_sb_q6_sig.ends_with("#3 {"), "unexpected dense sb q6k attr: {d_sb_q6_sig}");
        for kname in [
            "amda_ggml_mmq_t64x32_sb_q8_0",
            "amda_ggml_mmq_t64x64_sb_q8_0",
            "amda_ggml_mmq_t64x32_sb_q6_k",
            "amda_ggml_mmq_t64x64_sb_q6_k",
        ] {
            let sig = ir
                .lines()
                .find(|l| l.starts_with(&format!("define amdgpu_kernel void @{kname}(")))
                .unwrap_or_else(|| panic!("missing sig for {kname}"));
            assert!(sig.ends_with("#4 {"), "unexpected {kname} attr: {sig}");
        }

        // Verify SB prefetch serialization fix: ALL global prefetches precede ALL LDS stores.
        let fn_body = |kname: &str| {
            let start = ir.find(&format!("define amdgpu_kernel void @{kname}(")).unwrap();
            let rest = &ir[start..];
            let end = rest.find("\nexit_ret:\n  ret void\n}").unwrap();
            &rest[..end]
        };
        let glu_sb_body = fn_body("amda_ggml_mmq_id_glu_t64x32_sb_q8_0");
        let last_glu_pf = [
            "%sb_ys_lv =",
            "%sb_yq_lv_0 =",
            "%sb_u_0_wv0 =",
            "%sb_g_0_wv0 =",
            "%sb_g_0_w8 =",
        ]
        .iter()
        .map(|s| glu_sb_body.find(s).unwrap_or_else(|| panic!("missing {s}")))
        .max()
        .unwrap();
        let first_glu_st = [
            "%sb_ys_ys_dp =",
            "%sb_ys_yqi_0 =",
            "%sb_us_0_ast =",
            "%sb_gs_0_ast =",
        ]
        .iter()
        .map(|s| glu_sb_body.find(s).unwrap_or_else(|| panic!("missing {s}")))
        .min()
        .unwrap();
        assert!(
            last_glu_pf < first_glu_st,
            "IdGluT64x32Sb prefetches ({last_glu_pf}) must all precede LDS stores ({first_glu_st})"
        );

        let d_sb_body = fn_body("amda_ggml_mmq_t128x64_sb_q8_0");
        let last_d_pf = [
            "%sb_ys_lv =",
            "%sb_yq_lv_1 =",
            "%sb_u_0_wv0 =",
            "%sb_u_1_wv0 =",
            "%sb_u_1_w8 =",
        ]
        .iter()
        .map(|s| d_sb_body.find(s).unwrap_or_else(|| panic!("missing {s}")))
        .max()
        .unwrap();
        let first_d_st = [
            "%sb_ys_ys_dp =",
            "%sb_ys_yqi_0 =",
            "%sb_us_0_ast =",
            "%sb_us_1_ast =",
        ]
        .iter()
        .map(|s| d_sb_body.find(s).unwrap_or_else(|| panic!("missing {s}")))
        .min()
        .unwrap();
        assert!(
            last_d_pf < first_d_st,
            "T128x64Sb prefetches ({last_d_pf}) must all precede LDS stores ({first_d_st})"
        );

        let id_sb_body = fn_body("amda_ggml_mmq_id_t64x32_sb_q8_0");
        let last_id_pf = [
            "%sb_ys_lv =",
            "%sb_yq_lv_0 =",
            "%sb_u_0_wv0 =",
            "%sb_u_0_w8 =",
        ]
        .iter()
        .map(|s| id_sb_body.find(s).unwrap_or_else(|| panic!("missing {s}")))
        .max()
        .unwrap();
        let first_id_st = [
            "%sb_ys_ys_dp =",
            "%sb_ys_yqi_0 =",
            "%sb_us_0_ast =",
        ]
        .iter()
        .map(|s| id_sb_body.find(s).unwrap_or_else(|| panic!("missing {s}")))
        .min()
        .unwrap();
        assert!(
            last_id_pf < first_id_st,
            "IdT64x32Sb prefetches ({last_id_pf}) must all precede LDS stores ({first_id_st})"
        );

        for (kname, yq_last) in [
            ("amda_ggml_mmq_t64x32_sb_q8_0", "%sb_yq_lv_0 ="),
            ("amda_ggml_mmq_t64x64_sb_q8_0", "%sb_yq_lv_1 ="),
        ] {
            let body = fn_body(kname);
            let last_pf = [
                "%sb_ys_lv =",
                yq_last,
                "%sb_u_0_wv0 =",
                "%sb_u_0_w8 =",
            ]
            .iter()
            .map(|s| body.find(s).unwrap_or_else(|| panic!("{kname} missing {s}")))
            .max()
            .unwrap();
            let first_st = [
                "%sb_ys_ys_dp =",
                "%sb_ys_yqi_0 =",
                "%sb_us_0_ast =",
            ]
            .iter()
            .map(|s| body.find(s).unwrap_or_else(|| panic!("{kname} missing {s}")))
            .min()
            .unwrap();
            assert!(
                last_pf < first_st,
                "{kname} prefetches ({last_pf}) must all precede LDS stores ({first_st})"
            );
        }

        // Verify metadata integrity for all 84 emitted kernels (no invalid/overflowed fields).
        let metas = mmq_module_kernel_metadata_list(IsaTarget::Gfx942);
        assert_eq!(metas.len(), MMQ_KERNEL_COUNT);
        for m in &metas {
            assert_eq!(m.kernarg_segment_size, GGML_MMQ_KERNARG_BYTES);
            assert_eq!(m.private_segment_fixed_size, 0);
            assert_eq!(m.max_flat_workgroup_size, GGML_MMQ_THREADS);
            assert!(m.group_segment_fixed_size > 0 && m.group_segment_fixed_size <= 65_536);
            assert!(m.symbol == format!("{}.kd", m.name));
        }

        // Verify Option B coalescing IR is emitted on `bn == 32` MoE kernels and omitted on `IdT64x64`.
        for kname in [
            "amda_ggml_mmq_id_glu_t64x32_sb_q8_0",
            "amda_ggml_mmq_id_glu_t64x32_q8_0",
            "amda_ggml_mmq_id_t64x32_sb_q8_0",
            "amda_ggml_mmq_id_t64x32_q8_0",
        ] {
            let b = fn_body(kname);
            assert!(b.contains("moe_coal_chk:"), "{kname} missing moe_coal_chk");
            assert!(b.contains("moe_seam_par_hdr:"), "{kname} missing moe_seam_par_hdr");
            assert!(b.contains("moe_extra_par_hdr:"), "{kname} missing moe_extra_par_hdr");
            assert!(b.contains("%col_high_eff = phi i32"), "{kname} missing col_high_eff phi");
        }
        assert!(!fn_body("amda_ggml_mmq_id_t64x64_q8_0").contains("moe_coal_chk:"));
    }

    #[test]
    fn moe_option_b_coalesce_exact_coverage_across_all_tile_patterns() {
        // Builds exact upstream `mm_ids_helper_8` `tile_spec` (`tw_z = 16`) for given expert counts.
        // Negative counts represent `-1` dummy slots inserted at that sorted position.
        fn build_tile_spec(n_experts: i32, runs: &[(i32, usize)]) -> (usize, usize, Vec<[i32; 4]>, Vec<bool>) {
            let tw_z = 16usize;
            let n_slots: usize = runs.iter().map(|(_, c)| *c).sum();
            let n_seams = n_slots.div_ceil(tw_z);
            let mut tile_spec = vec![[-999i32, 0, 0, 0]; n_seams + n_experts as usize];
            let mut is_valid_slot = vec![false; n_slots];
            let mut seen_exp = vec![false; n_experts as usize];
            let mut cur = 0usize;
            for &(expert, count) in runs {
                let end = cur + count;
                if expert >= 0 {
                    seen_exp[expert as usize] = true;
                    for v in &mut is_valid_slot[cur..end] {
                        *v = true;
                    }
                }
                let mut cl = cur;
                let mut ch = cur + tw_z.min(count);
                while ch > cl.div_ceil(tw_z) * tw_z {
                    let seam = cl.div_ceil(tw_z);
                    tile_spec[seam] = [
                        expert,
                        cl as i32,
                        if expert < 0 { cl as i32 } else { ch as i32 },
                        0,
                    ];
                    cl = ch;
                    ch = (ch + tw_z).min(end);
                }
                if expert >= 0 {
                    tile_spec[n_seams + expert as usize] = [expert, cl as i32, ch as i32, 0];
                }
                cur = end;
            }
            for e in 0..n_experts as usize {
                if !seen_exp[e] {
                    tile_spec[n_seams + e] = [e as i32, 0, 0, 0];
                }
            }
            (n_slots, n_seams, tile_spec, is_valid_slot)
        }

        // Exact Rust mirror of the emitted Option B LLVM IR entry logic (`bn = 32, moe_sub_j = 1`).
        fn sim_option_b_entry(
            tile_spec: &[[i32; 4]],
            n_seams: u32,
            n_experts: u32,
            jt: u32,
        ) -> Option<(i32, i32, i32)> {
            let [expert, col_low_ts, col_high_ts, _] = tile_spec[jt as usize];
            if col_low_ts >= col_high_ts {
                return None;
            }
            let parity_is_odd = |start_k: u32, start_lo: i32| -> bool {
                let mut k = start_k;
                let mut lo = start_lo;
                let mut odd = false;
                while k > 0 {
                    let [pex, plo, phi, _] = tile_spec[(k - 1) as usize];
                    if pex == expert && phi == lo && plo < phi {
                        odd = !odd;
                        lo = plo;
                        k -= 1;
                    } else {
                        break;
                    }
                }
                odd
            };
            let mut col_high_eff = col_high_ts;
            if n_seams > 0 && expert >= 0 {
                if jt < n_seams {
                    if parity_is_odd(jt, col_low_ts) {
                        return None;
                    }
                    let mut merged_next = false;
                    let sn = jt + 1;
                    if sn < n_seams {
                        let [nex, nlo, nhi, _] = tile_spec[sn as usize];
                        if nex == expert && nlo == col_high_ts && nlo < nhi && nhi - col_low_ts <= 32 {
                            col_high_eff = nhi;
                            merged_next = true;
                        }
                    }
                    if !merged_next && (expert as u32) < n_experts {
                        let [xex, xlo, xhi, _] = tile_spec[(n_seams + expert as u32) as usize];
                        if xex == expert && xlo == col_high_ts && xlo < xhi && xhi - col_low_ts <= 32 {
                            col_high_eff = xhi;
                        }
                    }
                } else if col_low_ts >= 16 {
                    let sl = ((col_low_ts - 1) as u32) >> 4;
                    if sl < n_seams {
                        let [sex, slo, shi, _] = tile_spec[sl as usize];
                        if sex == expert
                            && shi == col_low_ts
                            && slo < shi
                            && col_high_ts - slo <= 32
                            && !parity_is_odd(sl, slo)
                        {
                            return None;
                        }
                    }
                }
            }
            let sub_low = col_low_ts;
            let sub_high = (sub_low + 32).min(col_high_eff);
            (sub_low < sub_high).then_some((expert, sub_low, sub_high))
        }

        let verify_case = |label: &str, n_experts: i32, runs: &[(i32, usize)], coal: bool| -> (usize, usize) {
            let (n_slots, n_seams, ts, is_valid) = build_tile_spec(n_experts, runs);
            let mut slot_owner = vec![-2i32; n_slots];
            let mut cur = 0usize;
            for &(e, c) in runs {
                for s in &mut slot_owner[cur..cur + c] {
                    *s = e;
                }
                cur += c;
            }
            let mut hit_count = vec![0u32; n_slots];
            let mut active_ctas = 0usize;
            let n_seams_arg = if coal { n_seams as u32 } else { 0 };
            for jt in 0..ts.len() as u32 {
                if let Some((ex, lo, hi)) = sim_option_b_entry(&ts, n_seams_arg, n_experts as u32, jt) {
                    active_ctas += 1;
                    assert!(ex >= 0, "{label}: negative expert {ex}");
                    let width = hi - lo;
                    assert!(
                        (1..=32).contains(&width),
                        "{label}: CTA width {width} out of 1..=32 for [{lo}, {hi})"
                    );
                    for col in lo..hi {
                        let idx = col as usize;
                        assert_eq!(slot_owner[idx], ex, "{label}: col {idx} wrong expert");
                        hit_count[idx] += 1;
                    }
                }
            }
            for idx in 0..n_slots {
                let expected = u32::from(is_valid[idx]);
                assert_eq!(
                    hit_count[idx], expected,
                    "{label}: col {idx} hit {} times (expected {expected})",
                    hit_count[idx]
                );
            }
            (active_ctas, n_seams)
        };

        // Empty (0 cols)
        let (c0, _) = verify_case("empty", 8, &[], true);
        assert_eq!(c0, 0);

        // Sweep every single expert size 1..=64 both at offset 0 and across every seam phase 0..16.
        for size in 1..=64usize {
            for prefix in 0..16usize {
                let mut runs = Vec::new();
                if prefix > 0 {
                    runs.push((0, prefix));
                }
                runs.push((1, size));
                runs.push((2, 7));
                let (c_coal, _) = verify_case(&format!("s{size}_p{prefix}_coal"), 4, &runs, true);
                let (c_raw, _) = verify_case(&format!("s{size}_p{prefix}_raw"), 4, &runs, false);
                assert!(c_coal <= c_raw, "s{size}_p{prefix}: coalescing must not add CTAs");
            }
        }

        // Targeted 1..16, 17..32, 33..48, 33..64, extra-tile boundary merges, and -1 dummy slots.
        let (c17, _) = verify_case("single_17_from_0", 4, &[(0, 17)], true);
        assert_eq!(c17, 1, "17 cols from 0 must merge seam[0]+extra[0] into 1 CTA");
        let (c31, _) = verify_case("single_31_from_0", 4, &[(0, 31)], true);
        assert_eq!(c31, 1, "31 cols from 0 must merge seam[0]+extra[0] into 1 CTA");
        let (c32, _) = verify_case("single_32_from_0", 4, &[(0, 32)], true);
        assert_eq!(c32, 1, "32 cols from 0 must merge seam[0]+seam[1] into 1 CTA");
        let (c33, _) = verify_case("single_33_from_0", 4, &[(0, 33)], true);
        assert_eq!(c33, 2, "33 cols from 0 must emit 2 CTAs (32 + 1)");
        let (c48, _) = verify_case("single_48_from_0", 4, &[(0, 48)], true);
        assert_eq!(c48, 2, "48 cols from 0 must emit 2 CTAs (32 + 16)");
        let (c64, _) = verify_case("single_64_from_0", 4, &[(0, 64)], true);
        assert_eq!(c64, 2, "64 cols from 0 must emit 2 CTAs (32 + 32)");
        let (c65, _) = verify_case("single_65_from_0", 4, &[(0, 65)], true);
        assert_eq!(c65, 3, "65 cols from 0 must emit 3 CTAs (32 + 32 + 1)");

        // Mixed `-1` dummy slots at start, middle, and end (note `-1` sorts before `0` in `mm_ids_helper_8`).
        verify_case(
            "with_neg1_and_gaps",
            16,
            &[
                (-1, 5),
                (0, 12),
                (1, 25),
                (3, 1),
                (4, 32),
                (5, 47),
                (7, 16),
                (8, 58),
                (12, 95),
                (15, 19),
            ],
            true,
        );

        // Realistic deterministic pseudo-random Qwen4-35B-A3B pp512 (`256` experts, `4096` slots)
        // and pp128 (`256` experts, `1024` slots) checks.
        for (label, n_tokens) in [("qwen4_pp128", 128usize), ("qwen4_pp512", 512usize)] {
            let n_experts = 256usize;
            let n_slots = n_tokens * 8;
            let mut counts = vec![0usize; n_experts];
            let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ n_tokens as u64;
            for _ in 0..n_slots {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                counts[(state as usize) % n_experts] += 1;
            }
            let runs: Vec<(i32, usize)> = counts
                .into_iter()
                .enumerate()
                .filter(|(_, c)| *c > 0)
                .map(|(e, c)| (e as i32, c))
                .collect();
            let (c_coal, _) = verify_case(label, n_experts as i32, &runs, true);
            let (c_raw, _) = verify_case(&format!("{label}_raw"), n_experts as i32, &runs, false);
            if n_tokens >= 512 {
                assert!(
                    c_coal < c_raw,
                    "{label}: expected fewer CTAs with Option B ({c_coal} vs {c_raw})"
                );
            } else {
                assert!(
                    c_coal <= c_raw,
                    "{label}: coalescing must not add CTAs ({c_coal} vs {c_raw})"
                );
            }
        }
    }

    #[test]
    fn sb_kloop_is_software_pipelined_with_valid_cfg_and_phis_across_targets() {
        use std::collections::{BTreeMap, BTreeSet};

        fn parse_fn_cfg(body: &str) -> BTreeMap<&str, (Vec<&str>, Vec<&str>)> {
            let mut blocks: BTreeMap<&str, (Vec<&str>, Vec<&str>)> = BTreeMap::new();
            let mut cur: Option<&str> = None;
            for raw in body.lines() {
                let line = raw.trim();
                if line.is_empty() || line.starts_with(';') || line.starts_with("define ") || line == "}" {
                    continue;
                }
                if let Some(lbl) = line.strip_suffix(':') {
                    if !lbl.contains(' ') {
                        assert!(
                            blocks.insert(lbl, (Vec::new(), Vec::new())).is_none(),
                            "duplicate basic block label `{lbl}`"
                        );
                        cur = Some(lbl);
                        continue;
                    }
                }
                let blk = cur.expect("instruction before first label");
                blocks.get_mut(blk).unwrap().0.push(line);
                if let Some(rest) = line.strip_prefix("br ") {
                    let mut search = rest;
                    while let Some(pos) = search.find("label %") {
                        let after = &search[pos + "label %".len()..];
                        let len = after
                            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                            .unwrap_or(after.len());
                        blocks.get_mut(blk).unwrap().1.push(&after[..len]);
                        search = &after[len..];
                    }
                }
            }
            blocks
        }

        fn extract_fn<'a>(ir: &'a str, kname: &str) -> &'a str {
            let needle = format!("define amdgpu_kernel void @{kname}(");
            let start = ir.find(&needle).unwrap_or_else(|| panic!("missing fn {kname}"));
            let rest = &ir[start..];
            let end = rest.find("\nexit_ret:\n  ret void\n}").unwrap();
            &rest[..end + "\nexit_ret:\n  ret void\n}".len()]
        }

        // Validate CFG + PHI predecessors + no duplicate labels across all 84 kernels × 3 targets.
        for target in [IsaTarget::Gfx942, IsaTarget::Gfx1100, IsaTarget::Gfx1200] {
            let ir = emit_mmq_module_llvm_ir(target).expect("emit mmq ir");
            let arch = MmqArch::from_target(target).expect("arch");
            for variant in MmqTileVariant::ALL {
                for qtype in GgmlMmQuantType::MMQ_ALL {
                    let kname = ggml_mmq_kernel_name(variant, qtype);
                    let body = extract_fn(&ir, &kname);
                    let cfg = parse_fn_cfg(body);
                    let mut preds: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
                    for (b, (_, succs)) in &cfg {
                        for &s in succs {
                            assert!(
                                cfg.contains_key(s),
                                "{target} {kname}: block `{b}` branches to missing `{s}`"
                            );
                            preds.entry(s).or_default().insert(b);
                        }
                    }
                    for (b, (insns, _)) in &cfg {
                        let actual_preds = preds.get(b).cloned().unwrap_or_default();
                        for insn in insns {
                            if let Some(pos) = insn.find(" = phi ") {
                                let mut phi_preds = BTreeSet::new();
                                let mut search = &insn[pos..];
                                while let Some(lb) = search.find(", %") {
                                    let after = &search[lb + 3..];
                                    let len = after
                                        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                                        .unwrap_or(after.len());
                                    phi_preds.insert(&after[..len]);
                                    search = &after[len..];
                                }
                                assert_eq!(
                                    phi_preds, actual_preds,
                                    "{target} {kname} block `{b}` phi mismatch: {insn}"
                                );
                            }
                        }
                    }

                    // Every single-buffered kernel must use the software-pipelined K-loop.
                    if !variant.uses_double_buffer(arch, qtype) {
                        for req in ["kloop_pre", "kloop_pre_end", "kloop", "kloop_pf", "kloop_pf_end", "kloop_cmp", "klatch", "klatch_end", "epi"] {
                            assert!(cfg.contains_key(req), "{target} {kname}: missing block `{req}`");
                        }
                        let pf_insns = &cfg["kloop_pf"].0;
                        assert!(
                            pf_insns.iter().any(|l| l.starts_with("%pf_ys_lv = load ")),
                            "{target} {kname}: missing Y prefetch in kloop_pf"
                        );
                        assert!(
                            pf_insns.iter().any(|l| l.starts_with("%pf_u_0_") && l.contains(" = load ")),
                            "{target} {kname}: missing X up prefetch in kloop_pf"
                        );
                        if variant.has_glu() {
                            assert!(
                                pf_insns.iter().any(|l| l.starts_with("%pf_g_0_") && l.contains(" = load ")),
                                "{target} {kname}: missing X gate prefetch in kloop_pf"
                            );
                        }
                        assert!(
                            !pf_insns.iter().any(|l| l.contains("store ")),
                            "{target} {kname}: kloop_pf must not store to LDS"
                        );

                        // Inside klatch: WAR barrier BEFORE all LDS stores, RAW barrier AFTER all LDS stores.
                        let klatch_pos = body.find("\nklatch:\n").unwrap();
                        let klatch_end_pos = body.find("\nklatch_end:\n").unwrap();
                        let klatch_slice = &body[klatch_pos..klatch_end_pos];
                        let bar = "call void @llvm.amdgcn.s.barrier()";
                        let first_bar = klatch_slice.find(bar).expect("klatch WAR barrier");
                        let last_bar = klatch_slice.rfind(bar).expect("klatch RAW barrier");
                        assert!(
                            first_bar < last_bar,
                            "{target} {kname}: klatch must have 2 barriers (WAR + RAW)"
                        );
                        let first_st = klatch_slice
                            .find("store ")
                            .expect("klatch must contain LDS stores");
                        let last_st = klatch_slice
                            .rfind("store ")
                            .expect("klatch must contain LDS stores");
                        assert!(
                            first_bar < first_st && last_st < last_bar,
                            "{target} {kname}: klatch LDS stores must lie strictly between WAR and RAW barriers"
                        );

                        // Final iteration skips klatch (and both barriers) directly to epi.
                        let unroll_ksub = arch == MmqArch::CdnaMfma
                            && !((variant.has_glu()
                                || matches!(variant, MmqTileVariant::T128x64 | MmqTileVariant::T128x64Sb))
                                && qtype == GgmlMmQuantType::Q6K);
                        let exit_blk = if unroll_ksub { "kloop_cmp" } else { "ksub_done" };
                        assert_eq!(
                            cfg[exit_blk].1,
                            vec!["klatch", "epi"],
                            "{target} {kname}: `{exit_blk}` must branch to klatch/epi"
                        );

                        // Single-buffer LDS: all stage offsets in klatch must be 0 (never double-buffered).
                        assert!(
                            !klatch_slice.contains("%w_a") && !klatch_slice.contains("%w_b"),
                            "{target} {kname}: SB klatch must not reference DB stage offsets"
                        );
                        // Sanity: double-buffer count stays 1x for all *_sb_* variants.
                        if matches!(
                            variant,
                            MmqTileVariant::T64x32Sb
                                | MmqTileVariant::T64x64Sb
                                | MmqTileVariant::IdT64x32Sb
                                | MmqTileVariant::IdGluT64x32Sb
                                | MmqTileVariant::T128x64Sb
                        ) {
                            assert!(
                                variant.total_lds_bytes(arch, qtype)
                                    == variant.lds_bytes(qtype) + variant.ids_lds_bytes(),
                                "{target} {kname}: SB LDS footprint changed"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn mmq_few_y_frag_swizzle_matches_quantize_mmq_few_store_cpu_ref() {
        // Simulate `quantize_mmq_few_store` (`quantize.cu:794`) into one 576-i32 unit (`144 int4`s),
        // then simulate `emit_prefetch_y_tile_few` + `scatter_few` LDS writes (`kb = 0, 1`),
        // verifying every `(col, sub-block, word)` and every `ds` word lands at the exact `lds_b`/`lds_db` index.
        let mut yg = vec![0u32; 576];
        for g in 0..8usize {
            for s in 0..8usize {
                for w in 0..8usize {
                    let k = w * 4;
                    let q_val = ((g as u32) << 16) | ((s as u32) << 8) | (w as u32);
                    let int4_idx = (s / 2) * 32 + 4 * g + (k % 16) / 4;
                    let sub_i32 = 2 * (s % 2) + k / 16;
                    yg[int4_idx * 4 + sub_i32] = q_val;
                }
                let ds_int4 = 4 * 32 + 4 * (g / 2) + s / 2;
                let ds_sub = 2 * (s % 2) + (g % 2);
                yg[ds_int4 * 4 + ds_sub] = 0xD000_0000 | ((g as u32) << 8) | (s as u32);
            }
        }

        for hu in 0..2usize {
            let mut lds_b = vec![u32::MAX; 32 * LDS_ROW_STRIDE_I32 as usize];
            let mut lds_db = vec![u32::MAX; 4 * 32];
            for tid in 0..256usize {
                // Scales (`tid < 128`, `col < 8`)
                let ys_col = tid >> 2;
                let ys_ks = tid & 3;
                if tid < 128 && ys_col < 8 {
                    let ys_li = ys_ks * 32 + ys_col;
                    let s = (hu << 2) | ys_ks;
                    let g = ys_col & 7;
                    let so = 512 + ((g >> 1) << 4) + (s << 1) + (g & 1);
                    lds_db[ys_li] = yg[so];
                }
                // Quants (`col < 8`)
                let yq_col = tid >> 3;
                let yq_ikl = (tid >> 2) & 1;
                let yq_t4 = tid & 3;
                if yq_col < 8 {
                    let g = yq_col & 7;
                    let ik = (hu << 1) | yq_ikl;
                    let qo = (ik << 7) + (g << 4) + (yq_t4 << 2);
                    let li_base = yq_col * LDS_ROW_STRIDE_I32 as usize + (yq_ikl << 4) + yq_t4;
                    for e in 0..4usize {
                        lds_b[li_base + e * 4] = yg[qo + e];
                    }
                }
            }
            // Verify every sub-block and word in `lds_b` and `lds_db`.
            for g in 0..8usize {
                for ks in 0..4usize {
                    let s = hu * 4 + ks;
                    assert_eq!(
                        lds_db[ks * 32 + g],
                        0xD000_0000 | ((g as u32) << 8) | (s as u32),
                        "ds mismatch hu={hu} g={g} ks={ks}"
                    );
                    for w in 0..8usize {
                        let expected = ((g as u32) << 16) | ((s as u32) << 8) | (w as u32);
                        assert_eq!(
                            lds_b[g * LDS_ROW_STRIDE_I32 as usize + ks * 8 + w],
                            expected,
                            "q mismatch hu={hu} g={g} ks={ks} w={w}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn mmq_few_lds_budget_and_decoder_bf16_split_k_and_moe() {
        assert_eq!(MMQ_KERNEL_COUNT, 98);
        assert_eq!(MmqTileVariant::ALL.len(), 14);
        for qt in [
            GgmlMmQuantType::Q8_0,
            GgmlMmQuantType::Q4K,
            GgmlMmQuantType::Q5K,
            GgmlMmQuantType::Q6K,
            GgmlMmQuantType::Iq4Xs,
        ] {
            for v in [MmqTileVariant::FewT64x32Sb, MmqTileVariant::FewIdT64x32Sb] {
                let lds = v.total_lds_bytes(MmqArch::CdnaMfma, qt);
                assert!(
                    lds <= 20_480,
                    "{v:?} {qt:?} used {lds} B > 20 KiB LDS"
                );
            }
        }

        const SIZES: [u32; 19] = [8, 8, 8, 8, 8, 4, 4, 4, 8, 4, 4, 8, 4, 4, 8, 4, 1, 8, 4];
        let mut off = 0u32;
        let args: Vec<KernelArgMetadata> = SIZES
            .iter()
            .map(|&sz| {
                let a = KernelArgMetadata {
                    name: format!("a_{off}"),
                    offset: off,
                    size: sz,
                    value_kind: if sz == 8 {
                        ValueKind::GlobalBuffer
                    } else {
                        ValueKind::ByValue
                    },
                };
                off += sz;
                a
            })
            .collect();
        let meta = KernelMetadata {
            name: "_Z13mul_mat_q_fewIL9ggml_type8ELi2ELi1ELb0ELb0EEv".to_owned(),
            symbol: "few.kd".to_owned(),
            kernarg_segment_size: off,
            group_segment_fixed_size: 69_632,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 128,
            args: args.clone(),
        };
        let mut ka = vec![0u8; off as usize];
        let wr_u64 = |b: &mut [u8], i: usize, v: u64| {
            let o = args[i].offset as usize;
            b[o..o + 8].copy_from_slice(&v.to_le_bytes());
        };
        let wr_u32 = |b: &mut [u8], i: usize, v: u32| {
            let o = args[i].offset as usize;
            b[o..o + 4].copy_from_slice(&v.to_le_bytes());
        };
        wr_u64(&mut ka, 0, 0x1000_0000);
        wr_u64(&mut ka, 1, 0x2000_0000);
        wr_u64(&mut ka, 4, 0x3000_0000);
        wr_u32(&mut ka, 5, 16); // nunits (4096 elems = 128 Q8_0 blocks)
        wr_u32(&mut ka, 6, 256); // nrows_x
        wr_u32(&mut ka, 7, 12); // ncols_dst (ncg=2)
        wr_u64(&mut ka, 8, (128 * 34) as u64); // stride_row_x bytes
        wr_u32(&mut ka, 9, 256); // stride_col_dst
        wr_u32(&mut ka, 10, 1); // channel_ratio
        wr_u64(&mut ka, 11, (256 * 128 * 34) as u64); // stride_channel_x bytes
        wr_u32(&mut ka, 12, 256 * 12); // stride_channel_dst
        wr_u32(&mut ka, 13, 1); // sample_ratio
        wr_u32(&mut ka, 18, 30); // GGML_TYPE_BF16

        let parsed = ParsedGgmlMmqFewSymbol {
            qtype: GgmlMmQuantType::Q8_0,
            ncg: 2,
            nmt: 1,
            has_ids: false,
        };
        let dec_bf16 =
            decode_ggml_mmq_few_launch_for_target(parsed, &meta, [16, 1, 1], &ka, 304, true)
                .expect("decode bf16");
        assert_eq!(dec_bf16.variant, MmqTileVariant::FewT64x32Sb);
        assert!(dec_bf16.is_bf16_dst);
        assert_eq!(dec_bf16.split_k, 1, "BF16 output must force split_k = 1");
        assert_eq!(dec_bf16.stride_row_x, 128);
        assert_eq!(
            u32::from_le_bytes(dec_bf16.kernarg[124..128].try_into().unwrap()),
            1
        );

        // F32 dense on CDNA with low CTA count enables Split-K.
        wr_u32(&mut ka, 18, 0);
        let dec_f32 =
            decode_ggml_mmq_few_launch_for_target(parsed, &meta, [16, 1, 1], &ka, 304, true)
                .expect("decode f32");
        assert!(!dec_f32.is_bf16_dst);
        assert!(dec_f32.split_k > 1);
        assert_eq!(dec_f32.dst_clear_words, 11 * 256 + 256);

        // MoE pairs variant.
        wr_u32(&mut ka, 7, 4);
        wr_u64(&mut ka, 17, 0x4000_0000);
        let parsed_moe = ParsedGgmlMmqFewSymbol {
            qtype: GgmlMmQuantType::Q8_0,
            ncg: 1,
            nmt: 1,
            has_ids: true,
        };
        let dec_moe =
            decode_ggml_mmq_few_launch_for_target(parsed_moe, &meta, [16, 6, 1], &ka, 304, true)
                .expect("decode moe");
        assert_eq!(dec_moe.variant, MmqTileVariant::FewIdT64x32Sb);
        assert!(dec_moe.is_moe);
        assert_eq!(dec_moe.split_k, 1);
        assert_eq!(dec_moe.grid_dim, [4, 6, 1]);
        assert_eq!(
            u64::from_le_bytes(dec_moe.kernarg[104..112].try_into().unwrap()),
            0x4000_0000
        );
    }
}
