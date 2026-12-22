//! AMDA Tile IR: matrix-core GEMM and Wave64 vectorized GEMV kernel generation.
//!
//! Emits hand-scheduled LLVM AMDGPU IR for CDNA (MFMA) and RDNA (WMMA):
//!
//! * `amda_tile_gemm_{f16,bf16}` (`64x64x32`) & `amda_tile128_gemm_{f16,bf16}` (`128x128x32`) —
//!   17-argument ABI matching the PTX `amda_gemm_*` cuBLAS kernels:
//!   `(A, B, C, m, n, k, lda, ldb, ldc, sa, sb, sc, ta, tb, alpha, beta, out_is_f32)`.
//! * `amda_tile_gemm_{f16,bf16}_batched_indirect` — 64x64 tiles with device pointer arrays
//!   on CDNA and gfx1201. The 14-argument ABI is shared with the PTX fallback.
//! * `amda_tile{,128}_gemm_lt_{a}_{b}` — 21-argument `cublasLt` ABI matching `amda_gemm_lt_*`:
//!   appends `(out_kind, bias_ptr, a_scale_ptr, b_scale_ptr, flags)` and decodes NVIDIA/OCP
//!   `e4m3fn` (bias 7) and `e5m2` (bias 15) bit-exactly into `half` during the double-buffered
//!   global prefetch so FP8 GEMMs execute at hardware `v_mfma_f32_16x16x16f16` throughput.
//! * `amda_tile_gemv_tn_{f16,bf16}` — 17-argument CDNA Wave64 vectorized GEMV (`OP_T x OP_N`,
//!   `n <= 8`, 4 Wave64s = 4 rows/workgroup) issuing 16-byte `<8 x half>` `global_load_dwordx4`
//!   coalesced 1 KiB HBM bursts + `ds_swizzle_b32` + LDS cross-half-wave reductions.
//!
//! Launch geometry:
//! * `64x64` tile: `block = (256, 1, 1)`, `grid = (ceil(m / 64), ceil(n / 64), batch)`, 18 KiB LDS.
//! * `128x128` tile: `block = (256, 1, 1)`, `grid = (ceil(m / 128), ceil(n / 128), batch)`, 36 KiB LDS
//!   (each wave owns a `64x64` quadrant = `4x4 = 16` MFMA accumulators = 32 MFMAs per `K = 32` slab).
//! * `gemv_tn`: `block = (256, 1, 1)`, `grid = (ceil(m / 4), 1, batch)`, 128 B LDS.
//!
//! Global-to-LDS staging uses vectorized `<8 x half>` / `<8 x i16>` (`global_load_dwordx4` +
//! `ds_write2_b64`) and `<8 x i8>` (`global_load_dwordx2`) loads whenever the K dimension is
//! contiguous and aligned, with a zero-VMEM fast-exit on the final software-pipelined slab and
//! predicated scalar fallback on ragged boundary tiles or strided layouts.

use amda_elf::{IsaTarget, KernelArgMetadata, KernelMetadata, ValueKind};
use std::fmt::Write as _;

/// Text sentinel passed to `cuModuleLoadData` to request the Tile GEMM module.
pub const TILE_GEMM_MODULE_SENTINEL: &str = "; AMDA_TILE_GEMM_MODULE";
/// Original cache tag for targets whose Tile GEMM module has not changed.
pub const TILE_GEMM_AOT_TAG: &[u8] = b"; AMDA_TILE_GEMM_MODULE v25";

/// Preserve existing AOT entries on targets whose generated module did not change.
pub fn tile_gemm_aot_tag(target: IsaTarget) -> &'static [u8] {
    if target == IsaTarget::Gfx1201 {
        b"; AMDA_TILE_GEMM_MODULE v26"
    } else {
        TILE_GEMM_AOT_TAG
    }
}

fn indirect_tile_supported(target: IsaTarget) -> bool {
    tile_mfma_supported(target) || target == IsaTarget::Gfx1201
}

/// 64x64 FP16 MFMA tile GEMM kernel name.
pub const TILE_GEMM_F16: &str = "amda_tile_gemm_f16";
/// 64x64 BF16 MFMA tile GEMM kernel name (gfx90a / gfx942).
pub const TILE_GEMM_BF16: &str = "amda_tile_gemm_bf16";
/// 64x64 FP16 pointer-array GEMM kernel name (CDNA and gfx1201).
pub const TILE_GEMM_F16_BATCHED_INDIRECT: &str = "amda_tile_gemm_f16_batched_indirect";
/// 64x64 BF16 pointer-array GEMM kernel name (gfx90a, gfx942, gfx950 and gfx1201).
pub const TILE_GEMM_BF16_BATCHED_INDIRECT: &str = "amda_tile_gemm_bf16_batched_indirect";
/// 128x128 FP16 MFMA tile GEMM kernel name.
pub const TILE128_GEMM_F16: &str = "amda_tile128_gemm_f16";
/// 128x128 BF16 MFMA tile GEMM kernel name (gfx90a / gfx942).
pub const TILE128_GEMM_BF16: &str = "amda_tile128_gemm_bf16";
/// Wave64 vectorized FP16 `OP_T x OP_N` (`n <= 8`) GEMV kernel name.
pub const TILE_GEMV_TN_F16: &str = "amda_tile_gemv_tn_f16";
/// Wave64 vectorized BF16 `OP_T x OP_N` (`n <= 8`) GEMV kernel name (gfx90a / gfx942).
pub const TILE_GEMV_TN_BF16: &str = "amda_tile_gemv_tn_bf16";
/// Output rows computed per workgroup by [`TILE_GEMV_TN_F16`] / [`TILE_GEMV_TN_BF16`] (4 Wave64s).
pub const TILE_GEMV_ROWS_PER_BLOCK: u32 = 4;

/// Returns `true` when `data` (optionally NUL terminated) is a Tile GEMM module request.
pub fn is_tile_gemm_module_request(data: &[u8]) -> bool {
    let trimmed = data
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map_or(&data[..0], |start| &data[start..]);
    trimmed.starts_with(TILE_GEMM_MODULE_SENTINEL.as_bytes())
}

/// Returns `true` if `target` has CDNA matrix cores usable by the FP16 MFMA tile kernel.
pub const fn tile_mfma_supported(target: IsaTarget) -> bool {
    matches!(
        target,
        IsaTarget::Gfx908 | IsaTarget::Gfx90a | IsaTarget::Gfx942 | IsaTarget::Gfx950
    )
}

/// Returns `true` if `target` supports the `16x16x16bf16` MFMA used by the CDNA BF16 tile kernel.
pub const fn tile_bf16_mfma_supported(target: IsaTarget) -> bool {
    matches!(target, IsaTarget::Gfx90a | IsaTarget::Gfx942 | IsaTarget::Gfx950)
}

/// Returns `true` if `target` has RDNA3 / RDNA3.5 / RDNA4 Wave32 `WMMA` matrix cores.
pub const fn tile_wmma_supported(target: IsaTarget) -> bool {
    target.is_gfx11_family() || target.is_gfx12_family()
}

/// Returns `true` if `target` supports hardware Matrix-Core Tile GEMM (`MFMA` on CDNA or `WMMA` on RDNA3/3.5/4).
pub const fn tile_matrix_core_supported(target: IsaTarget) -> bool {
    tile_mfma_supported(target) || tile_wmma_supported(target)
}

/// Returns `true` if `target` supports BF16 Matrix-Core Tile GEMM.
pub const fn tile_bf16_supported(target: IsaTarget) -> bool {
    tile_bf16_mfma_supported(target) || tile_wmma_supported(target)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MatrixArch {
    CdnaMfma,
    Gfx11Wmma,
    Gfx12Wmma,
}

impl MatrixArch {
    const fn from_target(target: IsaTarget) -> Option<Self> {
        if tile_mfma_supported(target) {
            Some(Self::CdnaMfma)
        } else if target.is_gfx11_family() {
            Some(Self::Gfx11Wmma)
        } else if target.is_gfx12_family() {
            Some(Self::Gfx12Wmma)
        } else {
            None
        }
    }

    const fn acc_lanes(self) -> u32 {
        match self {
            Self::CdnaMfma => 4,
            Self::Gfx11Wmma | Self::Gfx12Wmma => 8,
        }
    }

    const fn target_features(self) -> &'static str {
        match self {
            Self::CdnaMfma => "-wavefrontsize32,+wavefrontsize64",
            Self::Gfx11Wmma | Self::Gfx12Wmma => "+wavefrontsize32,-wavefrontsize64",
        }
    }
}

/// LLVM spelling of the BF16 MFMA operand vector (changed across LLVM releases).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bf16OperandAbi {
    /// `<4 x i16>` operands (LLVM 17 through at least 22).
    I16,
    /// `<4 x bfloat>` operands (fallback spelling).
    Bfloat,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GlobalElem {
    F16,
    Bf16,
    E4m3,
    E5m2,
}

impl GlobalElem {
    pub(crate) const fn suffix(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::E4m3 => "e4m3",
            Self::E5m2 => "e5m2",
        }
    }

    pub(crate) const fn is_fp8(self) -> bool {
        matches!(self, Self::E4m3 | Self::E5m2)
    }

    pub(crate) const fn global_ty(self) -> &'static str {
        match self {
            Self::F16 => "half",
            Self::Bf16 => "i16",
            Self::E4m3 | Self::E5m2 => "i8",
        }
    }

    pub(crate) const fn global_align(self) -> u32 {
        match self {
            Self::F16 | Self::Bf16 => 2,
            Self::E4m3 | Self::E5m2 => 1,
        }
    }

    const fn vec8_align(self) -> u32 {
        match self {
            Self::F16 | Self::Bf16 => 16,
            Self::E4m3 | Self::E5m2 => 8,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MfmaKind {
    F16,
    Bf16(Bf16OperandAbi),
}

impl MfmaKind {
    const fn lds_ty(self) -> &'static str {
        match self {
            Self::F16 => "half",
            Self::Bf16(_) => "i16",
        }
    }

    const fn lds_zero(self) -> &'static str {
        match self {
            Self::F16 => "0xH0000",
            Self::Bf16(_) => "0",
        }
    }
}

#[derive(Clone, Copy)]
struct TileKernelSpec<'a> {
    name: &'a str,
    target: IsaTarget,
    arch: MatrixArch,
    a_elem: GlobalElem,
    b_elem: GlobalElem,
    mfma: MfmaKind,
    is_lt: bool,
    indirect: bool,
}

pub(crate) const LT_TILE_PAIRS: [(&str, &str, GlobalElem, GlobalElem); 5] = [
    (
        "amda_tile_gemm_lt_f16_f16",
        "amda_tile128_gemm_lt_f16_f16",
        GlobalElem::F16,
        GlobalElem::F16,
    ),
    (
        "amda_tile_gemm_lt_e4m3_e4m3",
        "amda_tile128_gemm_lt_e4m3_e4m3",
        GlobalElem::E4m3,
        GlobalElem::E4m3,
    ),
    (
        "amda_tile_gemm_lt_e4m3_e5m2",
        "amda_tile128_gemm_lt_e4m3_e5m2",
        GlobalElem::E4m3,
        GlobalElem::E5m2,
    ),
    (
        "amda_tile_gemm_lt_e5m2_e4m3",
        "amda_tile128_gemm_lt_e5m2_e4m3",
        GlobalElem::E5m2,
        GlobalElem::E4m3,
    ),
    (
        "amda_tile_gemm_lt_e5m2_e5m2",
        "amda_tile128_gemm_lt_e5m2_e5m2",
        GlobalElem::E5m2,
        GlobalElem::E5m2,
    ),
];

pub(crate) const TILE_LT_BF16: &str = "amda_tile_gemm_lt_bf16_bf16";
const TILE128_LT_BF16: &str = "amda_tile128_gemm_lt_bf16_bf16";

/// Returns the 64x64 `amda_tile_gemm_lt_{a}_{b}` symbol name for operand suffixes `(a, b)`.
pub fn tile_lt_kernel_name(a_suffix: &str, b_suffix: &str) -> String {
    format!("amda_tile_gemm_lt_{a_suffix}_{b_suffix}")
}

/// Returns the 128x128 `amda_tile128_gemm_lt_{a}_{b}` symbol name for operand suffixes `(a, b)`.
pub fn tile128_lt_kernel_name(a_suffix: &str, b_suffix: &str) -> String {
    format!("amda_tile128_gemm_lt_{a_suffix}_{b_suffix}")
}

/// Kernel argument layout shared with the 17-arg PTX cuBLAS GEMM kernels.
pub fn tile_gemm_kernel_args() -> Vec<KernelArgMetadata> {
    const ARGS: [(&str, u32, u32, bool); 17] = [
        ("A_ptr", 0, 8, true),
        ("B_ptr", 8, 8, true),
        ("C_ptr", 16, 8, true),
        ("m", 24, 4, false),
        ("n", 28, 4, false),
        ("k", 32, 4, false),
        ("lda", 36, 4, false),
        ("ldb", 40, 4, false),
        ("ldc", 44, 4, false),
        ("stride_a", 48, 8, false),
        ("stride_b", 56, 8, false),
        ("stride_c", 64, 8, false),
        ("trans_a", 72, 4, false),
        ("trans_b", 76, 4, false),
        ("alpha", 80, 4, false),
        ("beta", 84, 4, false),
        ("out_is_f32", 88, 4, false),
    ];
    build_arg_metas(&ARGS)
}

/// Kernel argument layout shared with the 21-arg `cublasLt` GEMM kernels (`bias_ptr` 8-aligned at 96).
pub fn tile_lt_gemm_kernel_args() -> Vec<KernelArgMetadata> {
    const ARGS: [(&str, u32, u32, bool); 21] = [
        ("A_ptr", 0, 8, true),
        ("B_ptr", 8, 8, true),
        ("C_ptr", 16, 8, true),
        ("m", 24, 4, false),
        ("n", 28, 4, false),
        ("k", 32, 4, false),
        ("lda", 36, 4, false),
        ("ldb", 40, 4, false),
        ("ldc", 44, 4, false),
        ("stride_a", 48, 8, false),
        ("stride_b", 56, 8, false),
        ("stride_c", 64, 8, false),
        ("trans_a", 72, 4, false),
        ("trans_b", 76, 4, false),
        ("alpha", 80, 4, false),
        ("beta", 84, 4, false),
        ("out_kind", 88, 4, false),
        ("bias_ptr", 96, 8, true),
        ("a_scale_ptr", 104, 8, true),
        ("b_scale_ptr", 112, 8, true),
        ("flags", 120, 4, false),
    ];
    build_arg_metas(&ARGS)
}

fn build_arg_metas(spec: &[(&str, u32, u32, bool)]) -> Vec<KernelArgMetadata> {
    spec.iter()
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

/// Kernel argument layout shared with the 14-arg PTX `amda_gemm_*_batched_indirect` kernels.
pub fn tile_batched_indirect_gemm_kernel_args() -> Vec<KernelArgMetadata> {
    const ARGS: [(&str, u32, u32, bool); 14] = [
        ("A_array", 0, 8, true),
        ("B_array", 8, 8, true),
        ("C_array", 16, 8, true),
        ("m", 24, 4, false),
        ("n", 28, 4, false),
        ("k", 32, 4, false),
        ("lda", 36, 4, false),
        ("ldb", 40, 4, false),
        ("ldc", 44, 4, false),
        ("trans_a", 48, 4, false),
        ("trans_b", 52, 4, false),
        ("alpha", 56, 4, false),
        ("beta", 60, 4, false),
        ("out_is_f32", 64, 4, false),
    ];
    build_arg_metas(&ARGS)
}

/// Bytes of the kernarg segment for the 17-arg tile kernels (92 bytes rounded to 8).
pub const TILE_GEMM_KERNARG_BYTES: u32 = 96;
/// Bytes of the kernarg segment for the 14-arg batched-indirect tile kernels (68 bytes rounded to 8).
pub const TILE_BATCHED_INDIRECT_KERNARG_BYTES: u32 = 72;
/// Bytes of the kernarg segment for the 21-arg `cublasLt` tile kernels (124 bytes rounded to 8).
pub const TILE_LT_GEMM_KERNARG_BYTES: u32 = 128;
/// K depth staged per LDS buffer (two MFMA K-steps).
const TILE_BK: u32 = 32;
/// Padded LDS row length in 16-bit elements (K = 32 plus 4 elements of bank-spreading padding).
const TILE_LDS_ROW: u32 = 36;
/// Elements per LDS buffer per operand (64 rows).
const TILE_LDS_BUF_ELEMS: u32 = 64 * TILE_LDS_ROW;
/// Elements per LDS buffer per operand for 128x128 tiles (128 rows).
const TILE128_LDS_BUF_ELEMS: u32 = 128 * TILE_LDS_ROW;
/// LDS bytes per 64x64 workgroup: two operands x two (double-buffered) `[64][36]` 16-bit tiles (18,432 B).
pub const TILE_GEMM_LDS_BYTES: u32 = 2 * 2 * TILE_LDS_BUF_ELEMS * 2;
/// LDS bytes per 128x128 workgroup: two operands x two (double-buffered) `[128][36]` 16-bit tiles (36,864 B).
pub const TILE128_GEMM_LDS_BYTES: u32 = 2 * 2 * TILE128_LDS_BUF_ELEMS * 2;
/// LDS bytes per Wave64 GEMV workgroup (`[32 x float]` cross-half-wave scratch = 128 B).
pub const TILE_GEMV_LDS_BYTES: u32 = 32 * 4;

fn make_tile_meta(name: &str, kernarg_bytes: u32, lds_bytes: u32, args: Vec<KernelArgMetadata>) -> KernelMetadata {
    KernelMetadata {
        name: name.to_owned(),
        symbol: format!("{name}.kd"),
        kernarg_segment_size: kernarg_bytes,
        group_segment_fixed_size: lds_bytes,
        private_segment_fixed_size: 0,
        wavefront_size: 64,
        max_flat_workgroup_size: 256,
        args,
    }
}

/// Baseline metadata for a 17-arg 64x64 tile kernel (descriptor-derived fields are patched after linking).
pub fn tile_gemm_kernel_metadata(name: &str) -> KernelMetadata {
    make_tile_meta(name, TILE_GEMM_KERNARG_BYTES, TILE_GEMM_LDS_BYTES, tile_gemm_kernel_args())
}

/// Baseline metadata for a 21-arg 64x64 `cublasLt` tile kernel.
pub fn tile_lt_gemm_kernel_metadata(name: &str) -> KernelMetadata {
    make_tile_meta(
        name,
        TILE_LT_GEMM_KERNARG_BYTES,
        TILE_GEMM_LDS_BYTES,
        tile_lt_gemm_kernel_args(),
    )
}

/// Baseline metadata for a 17-arg 128x128 tile kernel.
pub fn tile128_gemm_kernel_metadata(name: &str) -> KernelMetadata {
    make_tile_meta(name, TILE_GEMM_KERNARG_BYTES, TILE128_GEMM_LDS_BYTES, tile_gemm_kernel_args())
}

/// Baseline metadata for a 21-arg 128x128 `cublasLt` tile kernel.
pub fn tile128_lt_gemm_kernel_metadata(name: &str) -> KernelMetadata {
    make_tile_meta(
        name,
        TILE_LT_GEMM_KERNARG_BYTES,
        TILE128_GEMM_LDS_BYTES,
        tile_lt_gemm_kernel_args(),
    )
}

/// Baseline metadata for a 14-arg 64x64 batched-indirect tile kernel.
pub fn tile_batched_indirect_gemm_kernel_metadata(name: &str) -> KernelMetadata {
    make_tile_meta(
        name,
        TILE_BATCHED_INDIRECT_KERNARG_BYTES,
        TILE_GEMM_LDS_BYTES,
        tile_batched_indirect_gemm_kernel_args(),
    )
}

/// Baseline metadata for a 17-arg Wave64 vectorized GEMV kernel.
pub fn tile_gemv_kernel_metadata(name: &str) -> KernelMetadata {
    make_tile_meta(name, TILE_GEMM_KERNARG_BYTES, TILE_GEMV_LDS_BYTES, tile_gemm_kernel_args())
}

/// Ordered metadata list for every kernel emitted by [`emit_tile_gemm_module_llvm_ir`].
pub fn tile_module_kernel_metadata_list(bf16: Option<Bf16OperandAbi>) -> Vec<KernelMetadata> {
    tile_module_kernel_metadata_list_for_target(IsaTarget::Gfx942, bf16)
}

/// Ordered metadata list for every kernel emitted by [`emit_tile_gemm_module_llvm_ir`] on `target`.
pub fn tile_module_kernel_metadata_list_for_target(
    target: IsaTarget,
    bf16: Option<Bf16OperandAbi>,
) -> Vec<KernelMetadata> {
    let mut out = vec![
        tile_gemm_kernel_metadata(TILE_GEMM_F16),
        tile128_gemm_kernel_metadata(TILE128_GEMM_F16),
        tile_gemv_kernel_metadata(TILE_GEMV_TN_F16),
    ];
    if bf16.is_some() {
        out.push(tile_gemm_kernel_metadata(TILE_GEMM_BF16));
        out.push(tile128_gemm_kernel_metadata(TILE128_GEMM_BF16));
        out.push(tile_gemv_kernel_metadata(TILE_GEMV_TN_BF16));
    }
    for &(name64, name128, _, _) in &LT_TILE_PAIRS {
        out.push(tile_lt_gemm_kernel_metadata(name64));
        out.push(tile128_lt_gemm_kernel_metadata(name128));
    }
    if bf16.is_some() {
        out.push(tile_lt_gemm_kernel_metadata(TILE_LT_BF16));
        out.push(tile128_lt_gemm_kernel_metadata(TILE128_LT_BF16));
    }
    if indirect_tile_supported(target) {
        out.push(tile_batched_indirect_gemm_kernel_metadata(
            TILE_GEMM_F16_BATCHED_INDIRECT,
        ));
        if bf16.is_some() {
            out.push(tile_batched_indirect_gemm_kernel_metadata(
                TILE_GEMM_BF16_BATCHED_INDIRECT,
            ));
        }
    }
    let wf = target.native_wave_size();
    for m in &mut out {
        m.wavefront_size = wf;
    }
    crate::tile_m8::append_m8_tile_kernel_metadata(&mut out, target, bf16);
    out
}

const TILE_DATALAYOUT: &str = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9";

/// Emits the Matrix-Core Tile GEMM (`MFMA` on CDNA, `WMMA` on RDNA3/3.5/4) + vectorized GEMV
/// LLVM module for `target`, or `None` on targets without matrix cores (`gfx1030`).
///
/// `bf16` selects whether (and with which operand spelling) the BF16 kernels are included.
pub fn emit_tile_gemm_module_llvm_ir(
    target: IsaTarget,
    bf16: Option<Bf16OperandAbi>,
) -> Option<String> {
    let arch = MatrixArch::from_target(target)?;
    let bf16 = bf16.filter(|_| tile_bf16_supported(target));
    let mut out = String::with_capacity(512 * 1024);
    let _ = writeln!(out, "; ModuleID = 'amda_tile_gemm'");
    let _ = writeln!(out, "target datalayout = \"{TILE_DATALAYOUT}\"");
    let _ = writeln!(out, "target triple = \"amdgcn-amd-amdhsa\"\n");
    out.push_str(
        "declare i32 @llvm.amdgcn.workitem.id.x() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.x() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.y() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.z() #1\n\
         declare void @llvm.amdgcn.s.barrier() #2\n\
         declare i32 @llvm.amdgcn.ds.swizzle(i32, i32 immarg) #3\n\
         declare float @llvm.fma.f32(float, float, float) #1\n\
         declare float @llvm.fabs.f32(float) #1\n\
         declare float @llvm.exp2.f32(float) #1\n\
         declare float @llvm.maxnum.f32(float, float) #1\n\
         declare i32 @llvm.umin.i32(i32, i32) #1\n",
    );
    match arch {
        MatrixArch::CdnaMfma => {
            out.push_str(
                "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half>, <4 x half>, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n",
            );
            if crate::tile_m8::tile_fp8_mfma_supported(target) {
                out.push_str(
                    "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.fp8.fp8(i64, i64, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n\
                     declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.fp8.bf8(i64, i64, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n\
                     declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.bf8.fp8(i64, i64, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n\
                     declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.bf8.bf8(i64, i64, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n\
                     declare <16 x float> @llvm.amdgcn.mfma.f32.32x32x8f16(<4 x half>, <4 x half>, <16 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n\
                     declare <16 x float> @llvm.amdgcn.mfma.f32.32x32x16.fp8.fp8(i64, i64, <16 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n\
                     declare <16 x float> @llvm.amdgcn.mfma.f32.32x32x16.fp8.bf8(i64, i64, <16 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n\
                     declare <16 x float> @llvm.amdgcn.mfma.f32.32x32x16.bf8.fp8(i64, i64, <16 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n\
                     declare <16 x float> @llvm.amdgcn.mfma.f32.32x32x16.bf8.bf8(i64, i64, <16 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n\
                     declare void @llvm.amdgcn.sched.barrier(i32 immarg) #2\n\
                     declare void @llvm.amdgcn.sched.group.barrier(i32 immarg, i32 immarg, i32 immarg) #2\n\
                     declare void @llvm.amdgcn.s.setprio(i16 immarg) #2\n\
                     declare i32 @llvm.amdgcn.readfirstlane(i32) #1\n\
                     declare void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32>, ptr addrspace(3), i32 immarg, i32, i32, i32 immarg, i32 immarg) #2\n",
                );
            } else {
                out.push_str(
                    "declare <16 x float> @llvm.amdgcn.mfma.f32.32x32x8f16(<4 x half>, <4 x half>, <16 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n",
                );
            }
            match bf16 {
                Some(Bf16OperandAbi::I16) => out.push_str(
                    "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k(<4 x i16>, <4 x i16>, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n\
                     declare <16 x float> @llvm.amdgcn.mfma.f32.32x32x8bf16.1k(<4 x i16>, <4 x i16>, <16 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n",
                ),
                Some(Bf16OperandAbi::Bfloat) => out.push_str(
                    "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k(<4 x bfloat>, <4 x bfloat>, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n\
                     declare <16 x float> @llvm.amdgcn.mfma.f32.32x32x8bf16.1k(<4 x bfloat>, <4 x bfloat>, <16 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n",
                ),
                None => {}
            }
        }
        MatrixArch::Gfx11Wmma => {
            out.push_str(
                "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16(<16 x half>, <16 x half>, <8 x float>) #3\n",
            );
            match bf16 {
                Some(Bf16OperandAbi::I16) => out.push_str(
                    "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16(<16 x i16>, <16 x i16>, <8 x float>) #3\n",
                ),
                Some(Bf16OperandAbi::Bfloat) => out.push_str(
                    "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16(<16 x bfloat>, <16 x bfloat>, <8 x float>) #3\n",
                ),
                None => {}
            }
        }
        MatrixArch::Gfx12Wmma => {
            out.push_str(
                "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16(<8 x half>, <8 x half>, <8 x float>) #3\n",
            );
            if crate::tile_m8::tile_fp8_wmma_supported(target) {
                out.push_str(
                    "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.fp8.fp8.v8f32.v2i32(<2 x i32>, <2 x i32>, <8 x float>) #3\n\
                     declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.fp8.bf8.v8f32.v2i32(<2 x i32>, <2 x i32>, <8 x float>) #3\n\
                     declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf8.fp8.v8f32.v2i32(<2 x i32>, <2 x i32>, <8 x float>) #3\n\
                     declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf8.bf8.v8f32.v2i32(<2 x i32>, <2 x i32>, <8 x float>) #3\n",
                );
            }
            match bf16 {
                Some(Bf16OperandAbi::I16) => out.push_str(
                    "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16(<8 x i16>, <8 x i16>, <8 x float>) #3\n",
                ),
                Some(Bf16OperandAbi::Bfloat) => out.push_str(
                    "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16(<8 x bfloat>, <8 x bfloat>, <8 x float>) #3\n",
                ),
                None => {}
            }
        }
    }
    out.push('\n');
    emit_tile_helpers(&mut out);

    for (name, tile_mn) in [(TILE_GEMM_F16, 64), (TILE128_GEMM_F16, 128)] {
        emit_tile_kernel(
            &mut out,
            TileKernelSpec {
                name,
                target,
                arch,
                a_elem: GlobalElem::F16,
                b_elem: GlobalElem::F16,
                mfma: MfmaKind::F16,
                is_lt: false,
                indirect: false,
            },
            tile_mn,
        );
    }
    emit_gemv_tn_kernel(&mut out, TILE_GEMV_TN_F16, GlobalElem::F16);

    if let Some(abi) = bf16 {
        for (name, tile_mn) in [(TILE_GEMM_BF16, 64), (TILE128_GEMM_BF16, 128)] {
            emit_tile_kernel(
                &mut out,
                TileKernelSpec {
                    name,
                    target,
                    arch,
                    a_elem: GlobalElem::Bf16,
                    b_elem: GlobalElem::Bf16,
                    mfma: MfmaKind::Bf16(abi),
                    is_lt: false,
                    indirect: false,
                },
                tile_mn,
            );
        }
        emit_gemv_tn_kernel(&mut out, TILE_GEMV_TN_BF16, GlobalElem::Bf16);
    }
    for &(name64, name128, a_elem, b_elem) in &LT_TILE_PAIRS {
        for (name, tile_mn) in [(name64, 64), (name128, 128)] {
            emit_tile_kernel(
                &mut out,
                TileKernelSpec {
                    name,
                    target,
                    arch,
                    a_elem,
                    b_elem,
                    mfma: MfmaKind::F16,
                    is_lt: true,
                    indirect: false,
                },
                tile_mn,
            );
        }
    }
    if let Some(abi) = bf16 {
        for (name, tile_mn) in [(TILE_LT_BF16, 64), (TILE128_LT_BF16, 128)] {
            emit_tile_kernel(
                &mut out,
                TileKernelSpec {
                    name,
                    target,
                    arch,
                    a_elem: GlobalElem::Bf16,
                    b_elem: GlobalElem::Bf16,
                    mfma: MfmaKind::Bf16(abi),
                    is_lt: true,
                    indirect: false,
                },
                tile_mn,
            );
        }
    }
    if indirect_tile_supported(target) {
        emit_tile_kernel(
            &mut out,
            TileKernelSpec {
                name: TILE_GEMM_F16_BATCHED_INDIRECT,
                target,
                arch,
                a_elem: GlobalElem::F16,
                b_elem: GlobalElem::F16,
                mfma: MfmaKind::F16,
                is_lt: false,
                indirect: true,
            },
            64,
        );
        if let Some(abi) = bf16 {
            emit_tile_kernel(
                &mut out,
                TileKernelSpec {
                    name: TILE_GEMM_BF16_BATCHED_INDIRECT,
                    target,
                    arch,
                    a_elem: GlobalElem::Bf16,
                    b_elem: GlobalElem::Bf16,
                    mfma: MfmaKind::Bf16(abi),
                    is_lt: false,
                    indirect: true,
                },
                64,
            );
        }
    }

    crate::tile_m8::emit_m8_cdna_kernels(&mut out, target, bf16);

    let _ = writeln!(
        out,
        "attributes #0 = {{ \"amdgpu-flat-work-group-size\"=\"256,256\" \"target-cpu\"=\"{}\" \"target-features\"=\"{}\" \"uniform-work-group-size\"=\"true\" }}\n\
         attributes #5 = {{ \"amdgpu-flat-work-group-size\"=\"512,512\" \"amdgpu-waves-per-eu\"=\"2,2\" \"target-cpu\"=\"{}\" \"target-features\"=\"{}\" \"uniform-work-group-size\"=\"true\" }}\n\
         attributes #6 = {{ \"amdgpu-flat-work-group-size\"=\"256,256\" \"amdgpu-waves-per-eu\"=\"2,2\" \"target-cpu\"=\"{}\" \"target-features\"=\"{}\" \"uniform-work-group-size\"=\"true\" }}\n\
         attributes #7 = {{ \"amdgpu-flat-work-group-size\"=\"256,256\" \"amdgpu-waves-per-eu\"=\"1,1\" \"target-cpu\"=\"{}\" \"target-features\"=\"{}\" \"uniform-work-group-size\"=\"true\" }}",
        target.as_str(),
        arch.target_features(),
        target.as_str(),
        arch.target_features(),
        target.as_str(),
        arch.target_features(),
        target.as_str(),
        arch.target_features()
    );
    out.push_str("attributes #1 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }\n");
    out.push_str("attributes #2 = { convergent nocallback nofree nounwind willreturn }\n");
    out.push_str("attributes #3 = { convergent nocallback nofree nosync nounwind willreturn memory(none) }\n");
    out.push_str("attributes #4 = { alwaysinline nocallback nofree nosync nounwind speculatable willreturn memory(none) }\n");
    if crate::tile_m8::tile_pingpong_supported(target) {
        out.push_str("\n!0 = distinct !{!0, !1}\n!1 = !{!\"llvm.loop.unroll.disable\"}\n");
    }
    Some(out)
}

/// Branchless bit-exact FP8 (`e4m3fn` / `e5m2`) -> `half` decoders, `bf16` RNE conversions, and
/// overflow-free tanh-GELU helper (`alwaysinline`).
fn emit_tile_helpers(out: &mut String) {
    out.push_str(
        "define internal half @__amda_e4m3_to_f16(i8 %b) #4 {\n\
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
         define internal half @__amda_e5m2_to_f16(i8 %b) #4 {\n\
         entry:\n\
         \x20 %u = zext i8 %b to i16\n\
         \x20 %bits = shl i16 %u, 8\n\
         \x20 %h = bitcast i16 %bits to half\n\
         \x20 ret half %h\n\
         }\n\n\
         define internal float @__amda_bf16_to_f32(i16 %h) #4 {\n\
         entry:\n\
         \x20 %z = zext i16 %h to i32\n\
         \x20 %s = shl i32 %z, 16\n\
         \x20 %f = bitcast i32 %s to float\n\
         \x20 ret float %f\n\
         }\n\n\
         define internal i16 @__amda_f32_to_bf16(float %v) #4 {\n\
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
         define internal float @__amda_gelu_tanh(float %x) #4 {\n\
         entry:\n\
         \x20 %x2 = fmul float %x, %x\n\
         \x20 %x3 = fmul float %x2, %x\n\
         \x20 %inner = call float @llvm.fma.f32(float %x3, float 0x3FA6E4E260000000, float %x)\n\
         \x20 %y = fmul float %inner, 0x3FE9884540000000\n\
         \x20 %ay = call float @llvm.fabs.f32(float %y)\n\
         \x20 %n2 = fmul float %ay, 0xC007154760000000\n\
         \x20 %e = call float @llvm.exp2.f32(float %n2)\n\
         \x20 %num = fsub float 1.0, %e\n\
         \x20 %den = fadd float 1.0, %e\n\
         \x20 %ta = fdiv float %num, %den\n\
         \x20 %neg = fcmp olt float %y, 0.0\n\
         \x20 %nta = fneg float %ta\n\
         \x20 %th = select i1 %neg, float %nta, float %ta\n\
         \x20 %p1 = fadd float 1.0, %th\n\
         \x20 %hx = fmul float %x, 0.5\n\
         \x20 %res = fmul float %hx, %p1\n\
         \x20 ret float %res\n\
         }\n\n\
         define internal <4 x i32> @__amda_fp8_sanitize_negzero_v4i32(<4 x i32> %x) #4 {\n\
         entry:\n\
         \x20 %t = and <4 x i32> %x, <i32 2139062143, i32 2139062143, i32 2139062143, i32 2139062143>\n\
         \x20 %s = add <4 x i32> %t, <i32 2139062143, i32 2139062143, i32 2139062143, i32 2139062143>\n\
         \x20 %m = or <4 x i32> %s, <i32 2139062143, i32 2139062143, i32 2139062143, i32 2139062143>\n\
         \x20 %out = and <4 x i32> %x, %m\n\
         \x20 ret <4 x i32> %out\n\
         }\n\n",
    );
}

fn emit_decode_to_lds_elem(out: &mut String, dst: &str, raw: &str, elem: GlobalElem) {
    match elem {
        GlobalElem::F16 | GlobalElem::Bf16 => {
            let _ = writeln!(out, "  {dst} = bitcast {gt} {raw} to {gt}", gt = elem.global_ty());
        }
        GlobalElem::E4m3 => {
            let _ = writeln!(out, "  {dst} = call half @__amda_e4m3_to_f16(i8 {raw})");
        }
        GlobalElem::E5m2 => {
            let _ = writeln!(out, "  {dst} = call half @__amda_e5m2_to_f16(i8 {raw})");
        }
    }
}

fn emit_vec8_decode(out: &mut String, tag: &str, elem: GlobalElem, st: &str) {
    match elem {
        GlobalElem::F16 | GlobalElem::Bf16 => {
            let _ = write!(
                out,
                "  %{tag}_vh0 = shufflevector <8 x {st}> %{tag}_vraw, <8 x {st}> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>\n  \
                 %{tag}_vh1 = shufflevector <8 x {st}> %{tag}_vraw, <8 x {st}> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>\n"
            );
        }
        GlobalElem::E4m3 | GlobalElem::E5m2 => {
            let fn_name = if elem == GlobalElem::E4m3 {
                "@__amda_e4m3_to_f16"
            } else {
                "@__amda_e5m2_to_f16"
            };
            for half in 0..2 {
                for lane in 0..4 {
                    let idx = 4 * half + lane;
                    let _ = write!(
                        out,
                        "  %{tag}_vb{idx} = extractelement <8 x i8> %{tag}_vraw, i32 {idx}\n  \
                         %{tag}_vd{idx} = call half {fn_name}(i8 %{tag}_vb{idx})\n"
                    );
                    if lane == 0 {
                        let _ = writeln!(
                            out,
                            "  %{tag}_vp{half}_0 = insertelement <4 x half> poison, half %{tag}_vd{idx}, i32 0"
                        );
                    } else {
                        let prev = lane - 1;
                        let dst = if lane == 3 {
                            format!("%{tag}_vh{half}")
                        } else {
                            format!("%{tag}_vp{half}_{lane}")
                        };
                        let _ = writeln!(
                            out,
                            "  {dst} = insertelement <4 x half> %{tag}_vp{half}_{prev}, half %{tag}_vd{idx}, i32 {lane}"
                        );
                    }
                }
            }
        }
    }
}

fn emit_tile_lane_mapping(out: &mut String, arch: MatrixArch, tile_mn: u32, use_native_fp8: bool) {
    match arch {
        MatrixArch::CdnaMfma => {
            let wave_shift = if tile_mn == 128 { 6u32 } else { 5u32 };
            let _ = write!(
                out,
                "  %wave = lshr i32 %tid, 6\n\
                 \x20 %lane = and i32 %tid, 63\n\
                 \x20 %l16 = and i32 %lane, 15\n\
                 \x20 %lg = lshr i32 %lane, 4\n\
                 \x20 %lk = shl i32 %lg, 2\n\
                 \x20 %w_and1 = and i32 %wave, 1\n\
                 \x20 %wm = shl i32 %w_and1, {wave_shift}\n\
                 \x20 %w_shr1 = lshr i32 %wave, 1\n\
                 \x20 %wn = shl i32 %w_shr1, {wave_shift}\n"
            );
        }
        MatrixArch::Gfx11Wmma => {
            let wm_shift = if tile_mn == 128 { 5u32 } else { 4u32 };
            let wn_shift = if tile_mn == 128 { 6u32 } else { 5u32 };
            let _ = write!(
                out,
                "  %wave = lshr i32 %tid, 5\n\
                 \x20 %lane = and i32 %tid, 31\n\
                 \x20 %l16 = and i32 %lane, 15\n\
                 \x20 %lg = lshr i32 %lane, 4\n\
                 \x20 %lk = add i32 0, 0\n\
                 \x20 %w_m = and i32 %wave, 3\n\
                 \x20 %wm = shl i32 %w_m, {wm_shift}\n\
                 \x20 %w_n = lshr i32 %wave, 2\n\
                 \x20 %wn = shl i32 %w_n, {wn_shift}\n"
            );
        }
        MatrixArch::Gfx12Wmma => {
            let wm_shift = if tile_mn == 128 { 5u32 } else { 4u32 };
            let wn_shift = if tile_mn == 128 { 6u32 } else { 5u32 };
            let lk_shift = if use_native_fp8 { 2u32 } else { 3u32 };
            let _ = write!(
                out,
                "  %wave = lshr i32 %tid, 5\n\
                 \x20 %lane = and i32 %tid, 31\n\
                 \x20 %l16 = and i32 %lane, 15\n\
                 \x20 %lg = lshr i32 %lane, 4\n\
                 \x20 %lk = shl i32 %lg, {lk_shift}\n\
                 \x20 %w_m = and i32 %wave, 3\n\
                 \x20 %wm = shl i32 %w_m, {wm_shift}\n\
                 \x20 %w_n = lshr i32 %wave, 2\n\
                 \x20 %wn = shl i32 %w_n, {wn_shift}\n"
            );
        }
    }
}

fn emit_tile_kernel(out: &mut String, spec: TileKernelSpec<'_>, tile_mn: u32) {
    debug_assert!(tile_mn == 64 || tile_mn == 128);
    let name = spec.name;
    let use_native_fp8 =
        crate::tile_m8::tile_fp8_native_supported(spec.target)
            && spec.a_elem.is_fp8()
            && spec.b_elem.is_fp8();
    let needs_fnuz_bridge = use_native_fp8 && spec.target == IsaTarget::Gfx942;
    let bk_tile: u32 = if use_native_fp8 { 64 } else { TILE_BK };
    let st = if use_native_fp8 { "i16" } else { spec.mfma.lds_ty() };
    let zero = if use_native_fp8 { "0" } else { spec.mfma.lds_zero() };
    let arch = spec.arch;
    let tile_shift = if tile_mn == 128 { 7u32 } else { 6u32 };
    let chunks = tile_mn / 64;
    let (sub_m, sub_n) = match arch {
        MatrixArch::CdnaMfma => (tile_mn / 32, tile_mn / 32),
        MatrixArch::Gfx11Wmma | MatrixArch::Gfx12Wmma => (tile_mn / 64, tile_mn / 32),
    };
    let acc_lanes = arch.acc_lanes();
    let lds_buf_elems = tile_mn * TILE_LDS_ROW;
    let _ = writeln!(
        out,
        "@{name}.lds_a = internal addrspace(3) global [{lds} x {st}] undef, align 16\n\
         @{name}.lds_b = internal addrspace(3) global [{lds} x {st}] undef, align 16\n",
        lds = 2 * lds_buf_elems
    );
    if spec.indirect {
        debug_assert!(!spec.is_lt);
        let _ = writeln!(
            out,
            "define amdgpu_kernel void @{name}(ptr addrspace(1) %A_array, ptr addrspace(1) %B_array, ptr addrspace(1) %C_array, \
             i32 %m, i32 %n, i32 %k, i32 %lda, i32 %ldb, i32 %ldc, \
             i32 %ta, i32 %tb, float %alpha_in, float %beta, i32 %out_f32) #0 {{"
        );
    } else if spec.is_lt {
        let _ = writeln!(
            out,
            "define amdgpu_kernel void @{name}(ptr addrspace(1) %A, ptr addrspace(1) %B, ptr addrspace(1) %C, \
             i32 %m, i32 %n, i32 %k, i32 %lda, i32 %ldb, i32 %ldc, i64 %sa, i64 %sb, i64 %sc, \
             i32 %ta, i32 %tb, float %alpha_in, float %beta, i32 %out_kind, ptr addrspace(1) %bias_ptr, \
             ptr addrspace(1) %a_scale_ptr, ptr addrspace(1) %b_scale_ptr, i32 %flags) #0 {{"
        );
    } else {
        let _ = writeln!(
            out,
            "define amdgpu_kernel void @{name}(ptr addrspace(1) %A, ptr addrspace(1) %B, ptr addrspace(1) %C, \
             i32 %m, i32 %n, i32 %k, i32 %lda, i32 %ldb, i32 %ldc, i64 %sa, i64 %sb, i64 %sc, \
             i32 %ta, i32 %tb, float %alpha_in, float %beta, i32 %out_f32) #0 {{"
        );
    }
    let a_va_mask = if use_native_fp8 { 15u64 } else { u64::from(spec.a_elem.vec8_align() - 1) };
    let b_va_mask = if use_native_fp8 { 15u64 } else { u64::from(spec.b_elem.vec8_align() - 1) };
    let vec_elem_cnt: u32 = if use_native_fp8 { 16 } else { 8 };
    let vec_elem_mask: u32 = vec_elem_cnt - 1;
    let kq_shift: u32 = if use_native_fp8 { 4 } else { 3 };
    let lds_kq_shift: u32 = 3; // 8 x i16s = 16B per chunk in LDS
    if spec.indirect {
        let _ = write!(
            out,
            "entry:\n\
             \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
             \x20 %bx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
             \x20 %by = call i32 @llvm.amdgcn.workgroup.id.y()\n\
             \x20 %bz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
             \x20 %row_base = shl i32 %bx, {tile_shift}\n\
             \x20 %col_base = shl i32 %by, {tile_shift}\n\
             \x20 %bz64 = zext i32 %bz to i64\n\
             \x20 %c_pp = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %C_array, i64 %bz64\n\
             \x20 %C = load ptr addrspace(1), ptr addrspace(1) %c_pp, align 8\n\
             \x20 %c_off = add i64 0, 0\n\
             \x20 %ldc64 = zext i32 %ldc to i64\n"
        );
        // The zero-K edge goes directly to the epilogue, which needs lane
        // coordinates even when no address in A or B may be dereferenced.
        emit_tile_lane_mapping(out, arch, tile_mn, use_native_fp8);
        out.push_str(
            "\x20 %alpha = fadd float %alpha_in, 0.0\n\
             \x20 %k_zero = icmp eq i32 %k, 0\n\
             \x20 br i1 %k_zero, label %epi, label %k_prep\n\n\
             k_prep:\n\
             \x20 %a_pp = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %A_array, i64 %bz64\n\
             \x20 %A = load ptr addrspace(1), ptr addrspace(1) %a_pp, align 8\n\
             \x20 %b_pp = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %B_array, i64 %bz64\n\
             \x20 %B = load ptr addrspace(1), ptr addrspace(1) %b_pp, align 8\n\
             \x20 %a_off = add i64 0, 0\n\
             \x20 %b_off = add i64 0, 0\n\
             \x20 %ta_nz = icmp ne i32 %ta, 0\n\
             \x20 %tb_nz = icmp ne i32 %tb, 0\n\
             \x20 %tb_z = icmp eq i32 %tb, 0\n\
             \x20 %lda64 = zext i32 %lda to i64\n\
             \x20 %ldb64 = zext i32 %ldb to i64\n"
        );
    } else {
        let _ = write!(
            out,
            "entry:\n\
             \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
             \x20 %bx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
             \x20 %by = call i32 @llvm.amdgcn.workgroup.id.y()\n\
             \x20 %bz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
             \x20 %row_base = shl i32 %bx, {tile_shift}\n\
             \x20 %col_base = shl i32 %by, {tile_shift}\n\
             \x20 %bz64 = zext i32 %bz to i64\n\
             \x20 %a_off = mul i64 %bz64, %sa\n\
             \x20 %b_off = mul i64 %bz64, %sb\n\
             \x20 %c_off = mul i64 %bz64, %sc\n\
             \x20 %ta_nz = icmp ne i32 %ta, 0\n\
             \x20 %tb_nz = icmp ne i32 %tb, 0\n\
             \x20 %tb_z = icmp eq i32 %tb, 0\n\
             \x20 %lda64 = zext i32 %lda to i64\n\
             \x20 %ldb64 = zext i32 %ldb to i64\n\
             \x20 %ldc64 = zext i32 %ldc to i64\n"
        );
    }
    let _ = write!(
        out,
        "  %a_pi = ptrtoint ptr addrspace(1) %A to i64\n\
         \x20 %a_pm = and i64 %a_pi, {a_va_mask}\n\
         \x20 %a_pok = icmp eq i64 %a_pm, 0\n\
         \x20 %a_ldm = and i32 %lda, {vec_elem_mask}\n\
         \x20 %a_ldok = icmp eq i32 %a_ldm, 0\n\
         \x20 %a_ofm = and i64 %a_off, {vec_elem_mask}\n\
         \x20 %a_ofok = icmp eq i64 %a_ofm, 0\n\
         \x20 %a_vc0 = and i1 %ta_nz, %a_pok\n\
         \x20 %a_vc1 = and i1 %a_ldok, %a_ofok\n\
         \x20 %a_vec_cfg = and i1 %a_vc0, %a_vc1\n\
         \x20 %b_pi = ptrtoint ptr addrspace(1) %B to i64\n\
         \x20 %b_pm = and i64 %b_pi, {b_va_mask}\n\
         \x20 %b_pok = icmp eq i64 %b_pm, 0\n\
         \x20 %b_ldm = and i32 %ldb, {vec_elem_mask}\n\
         \x20 %b_ldok = icmp eq i32 %b_ldm, 0\n\
         \x20 %b_ofm = and i64 %b_off, {vec_elem_mask}\n\
         \x20 %b_ofok = icmp eq i64 %b_ofm, 0\n\
         \x20 %b_vc0 = and i1 %tb_z, %b_pok\n\
         \x20 %b_vc1 = and i1 %b_ldok, %b_ofok\n\
         \x20 %b_vec_cfg = and i1 %b_vc0, %b_vc1\n\
         \x20 %tid_d4 = lshr i32 %tid, 2\n\
         \x20 %tid_m4 = and i32 %tid, 3\n\
         \x20 %kq_c = shl i32 %tid_m4, {kq_shift}\n\
         \x20 %lkq_c = shl i32 %tid_m4, {lds_kq_shift}\n\
         \x20 %tid_m64 = and i32 %tid, 63\n\
         \x20 %tid_d64 = lshr i32 %tid, 6\n\
         \x20 %kq_s = shl i32 %tid_d64, {kq_shift}\n\
         \x20 %lkq_s = shl i32 %tid_d64, {lds_kq_shift}\n\
         \x20 %a_row0 = select i1 %ta_nz, i32 %tid_d4, i32 %tid_m64\n\
         \x20 %a_kq = select i1 %ta_nz, i32 %kq_c, i32 %kq_s\n\
         \x20 %a_lkq = select i1 %ta_nz, i32 %lkq_c, i32 %lkq_s\n\
         \x20 %a_kq_end = add i32 %a_kq, {vec_elem_cnt}\n\
         \x20 %a_kq64 = zext i32 %a_kq to i64\n\
         \x20 %b_col0 = select i1 %tb_nz, i32 %tid_m64, i32 %tid_d4\n\
         \x20 %b_kq = select i1 %tb_nz, i32 %kq_s, i32 %kq_c\n\
         \x20 %b_lkq = select i1 %tb_nz, i32 %lkq_s, i32 %lkq_c\n\
         \x20 %b_kq_end = add i32 %b_kq, {vec_elem_cnt}\n\
         \x20 %b_kq64 = zext i32 %b_kq to i64\n"
    );

    for c in 0..chunks {
        let line_off = c * 64;
        let _ = write!(
            out,
            "  %a{c}_row = add i32 %a_row0, {line_off}\n\
             \x20 %a{c}_row_g = add i32 %row_base, %a{c}_row\n\
             \x20 %a{c}_row_ok = icmp ult i32 %a{c}_row_g, %m\n\
             \x20 %a{c}_vbase_ok = and i1 %a_vec_cfg, %a{c}_row_ok\n\
             \x20 %a{c}_row_g64 = zext i32 %a{c}_row_g to i64\n\
             \x20 %a{c}_row_ld = mul i64 %a{c}_row_g64, %lda64\n\
             \x20 %a{c}_vic0 = add i64 %a{c}_row_ld, %a_off\n\
             \x20 %a{c}_vic_base = add i64 %a{c}_vic0, %a_kq64\n\
             \x20 %a{c}_st_row = mul i32 %a{c}_row, {rs}\n\
             \x20 %a{c}_st_idx = add i32 %a{c}_st_row, %a_lkq\n\
             \x20 %b{c}_col = add i32 %b_col0, {line_off}\n\
             \x20 %b{c}_col_g = add i32 %col_base, %b{c}_col\n\
             \x20 %b{c}_col_ok = icmp ult i32 %b{c}_col_g, %n\n\
             \x20 %b{c}_vbase_ok = and i1 %b_vec_cfg, %b{c}_col_ok\n\
             \x20 %b{c}_col_g64 = zext i32 %b{c}_col_g to i64\n\
             \x20 %b{c}_col_ld = mul i64 %b{c}_col_g64, %ldb64\n\
             \x20 %b{c}_vic0 = add i64 %b{c}_col_ld, %b_off\n\
             \x20 %b{c}_vic_base = add i64 %b{c}_vic0, %b_kq64\n\
             \x20 %b{c}_st_row = mul i32 %b{c}_col, {rs}\n\
             \x20 %b{c}_st_idx = add i32 %b{c}_st_row, %b_lkq\n",
            rs = TILE_LDS_ROW
        );
    }

    if !spec.indirect {
        emit_tile_lane_mapping(out, arch, tile_mn, use_native_fp8);
    }
    for idx in 0..sub_m {
        let off = idx * 16;
        let tag = format!("a{idx}");
        let _ = write!(
            out,
            "  %{tag}_r0 = add i32 %wm, %l16\n  %{tag}_r = add i32 %{tag}_r0, {off}\n  \
             %{tag}_rs = mul i32 %{tag}_r, {rs}\n  %{tag}_idx = add i32 %{tag}_rs, %lk\n",
            rs = TILE_LDS_ROW
        );
    }
    for idx in 0..sub_n {
        let off = idx * 16;
        let tag = format!("b{idx}");
        let _ = write!(
            out,
            "  %{tag}_r0 = add i32 %wn, %l16\n  %{tag}_r = add i32 %{tag}_r0, {off}\n  \
             %{tag}_rs = mul i32 %{tag}_r, {rs}\n  %{tag}_idx = add i32 %{tag}_rs, %lk\n",
            rs = TILE_LDS_ROW
        );
    }

    if spec.indirect {
        out.push_str("  br label %pro\n\npro:\n");
    } else {
        if spec.is_lt {
            out.push_str(
                "  %as_i = ptrtoint ptr addrspace(1) %a_scale_ptr to i64\n\
                 \x20 %as_nz = icmp ne i64 %as_i, 0\n\
                 \x20 br i1 %as_nz, label %as_ld, label %bs_chk\n\
                 as_ld:\n\
                 \x20 %as_v = load float, ptr addrspace(1) %a_scale_ptr, align 4\n\
                 \x20 %al_a = fmul float %alpha_in, %as_v\n\
                 \x20 br label %bs_chk\n\
                 bs_chk:\n\
                 \x20 %al1 = phi float [ %alpha_in, %entry ], [ %al_a, %as_ld ]\n\
                 \x20 %bs_i = ptrtoint ptr addrspace(1) %b_scale_ptr to i64\n\
                 \x20 %bs_nz = icmp ne i64 %bs_i, 0\n\
                 \x20 br i1 %bs_nz, label %bs_ld, label %k_chk\n\
                 bs_ld:\n\
                 \x20 %bs_v = load float, ptr addrspace(1) %b_scale_ptr, align 4\n\
                 \x20 %al_b = fmul float %al1, %bs_v\n\
                 \x20 br label %k_chk\n\
                 k_chk:\n\
                 \x20 %alpha0 = phi float [ %al1, %bs_chk ], [ %al_b, %bs_ld ]\n",
            );
        } else {
            out.push_str("  br label %k_chk\n\nk_chk:\n  %alpha0 = fadd float %alpha_in, 0.0\n");
        }
        if needs_fnuz_bridge {
            out.push_str("  %alpha = fmul float %alpha0, 4.0\n");
        } else {
            out.push_str("  %alpha = fadd float %alpha0, 0.0\n");
        }
        out.push_str("  %k_zero = icmp eq i32 %k, 0\n  br i1 %k_zero, label %epi, label %pro\n\npro:\n");
    }

    let emit_stage = |out: &mut String, pfx: &str, kbase: &str| {
        let _ = writeln!(out, "  br label %{pfx}_s0\n{pfx}_s0:");
        let mut cur_lbl = format!("{pfx}_s0");
        for (op, elem, base, off, kq, tr) in [
            ("a", spec.a_elem, "%A", "%a_off", "%a_kq", "%ta_nz"),
            ("b", spec.b_elem, "%B", "%b_off", "%b_kq", "%tb_nz"),
        ] {
            let ld = if op == "a" { "%lda64" } else { "%ldb64" };
            let gt = elem.global_ty();
            let ga = elem.global_align();
            let va = if use_native_fp8 { 16 } else { elem.vec8_align() };
            for c in 0..chunks {
                let tag = format!("{pfx}{op}c{c}");
                let line_ok = if op == "a" {
                    format!("%a{c}_row_ok")
                } else {
                    format!("%b{c}_col_ok")
                };
                let line_ld = if op == "a" {
                    format!("%a{c}_row_ld")
                } else {
                    format!("%b{c}_col_ld")
                };
                let gidx = if op == "a" {
                    format!("%a{c}_row_g64")
                } else {
                    format!("%b{c}_col_g64")
                };
                let _ = write!(
                    out,
                    "  %{tag}_kin = icmp ult i32 {kbase}, %k\n  \
                     br i1 %{tag}_kin, label %{tag}_act, label %{tag}_end\n\
                     {tag}_act:\n  %{tag}_kend = add i32 {kbase}, %{op}_kq_end\n  \
                     %{tag}_kle = icmp ule i32 %{tag}_kend, %k\n  \
                     %{tag}_vok = and i1 %{op}{c}_vbase_ok, %{tag}_kle\n  \
                     br i1 %{tag}_vok, label %{tag}_vec, label %{tag}_scl\n\
                     {tag}_vec:\n  %{tag}_kb64 = zext i32 {kbase} to i64\n  \
                     %{tag}_vi = add i64 %{op}{c}_vic_base, %{tag}_kb64\n  \
                     %{tag}_vp = getelementptr inbounds {gt}, ptr addrspace(1) {base}, i64 %{tag}_vi\n"
                );
                if use_native_fp8 {
                    let _ = write!(
                        out,
                        "  %{tag}_vraw16 = load <16 x i8>, ptr addrspace(1) %{tag}_vp, align 16\n  \
                         %{tag}_vi4_0 = bitcast <16 x i8> %{tag}_vraw16 to <4 x i32>\n"
                    );
                    if needs_fnuz_bridge {
                        let _ = writeln!(
                            out,
                            "  %{tag}_vi4 = call <4 x i32> @__amda_fp8_sanitize_negzero_v4i32(<4 x i32> %{tag}_vi4_0)"
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "  %{tag}_vi4 = bitcast <4 x i32> %{tag}_vi4_0 to <4 x i32>"
                        );
                    }
                    let _ = write!(
                        out,
                        "  %{tag}_vraw = bitcast <4 x i32> %{tag}_vi4 to <8 x i16>\n  \
                         %{tag}_vh0 = shufflevector <8 x i16> %{tag}_vraw, <8 x i16> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>\n  \
                         %{tag}_vh1 = shufflevector <8 x i16> %{tag}_vraw, <8 x i16> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>\n  \
                         br label %{tag}_end\n\
                         {tag}_scl:\n"
                    );
                    for e in 0..16 {
                        let v = format!("{tag}_e{e}");
                        let _ = write!(
                            out,
                            "  %{v}_kl = add i32 {kq}, {e}\n  %{v}_k = add i32 {kbase}, %{v}_kl\n  \
                             %{v}_kok = icmp ult i32 %{v}_k, %k\n  %{v}_ok = and i1 {line_ok}, %{v}_kok\n  \
                             %{v}_k64 = zext i32 %{v}_k to i64\n  %{v}_ic = add i64 {line_ld}, %{v}_k64\n  \
                             %{v}_ks = mul i64 %{v}_k64, {ld}\n  %{v}_is = add i64 %{v}_ks, {gidx}\n"
                        );
                        if op == "a" {
                            let _ = writeln!(out, "  %{v}_i0 = select i1 {tr}, i64 %{v}_ic, i64 %{v}_is");
                        } else {
                            let _ = writeln!(out, "  %{v}_i0 = select i1 {tr}, i64 %{v}_is, i64 %{v}_ic");
                        }
                        let _ = write!(
                            out,
                            "  %{v}_i1 = add i64 %{v}_i0, {off}\n  %{v}_i = select i1 %{v}_ok, i64 %{v}_i1, i64 {off}\n  \
                             %{v}_p = getelementptr inbounds i8, ptr addrspace(1) {base}, i64 %{v}_i\n  \
                             %{v}_ld = load i8, ptr addrspace(1) %{v}_p, align 1\n  \
                             %{v}_val = select i1 %{v}_ok, i8 %{v}_ld, i8 0\n"
                        );
                    }
                    out.push_str(&format!(
                        "  %{tag}_sv_0 = insertelement <16 x i8> poison, i8 %{tag}_e0_val, i32 0\n"
                    ));
                    for e in 1..16 {
                        let prev = e - 1;
                        let dst = if e == 15 {
                            format!("%{tag}_sv_raw0")
                        } else {
                            format!("%{tag}_sv_{e}")
                        };
                        let _ = writeln!(
                            out,
                            "  {dst} = insertelement <16 x i8> %{tag}_sv_{prev}, i8 %{tag}_e{e}_val, i32 {e}"
                        );
                    }
                    let _ = writeln!(
                        out,
                        "  %{tag}_si4_0 = bitcast <16 x i8> %{tag}_sv_raw0 to <4 x i32>"
                    );
                    if needs_fnuz_bridge {
                        let _ = writeln!(
                            out,
                            "  %{tag}_si4 = call <4 x i32> @__amda_fp8_sanitize_negzero_v4i32(<4 x i32> %{tag}_si4_0)"
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "  %{tag}_si4 = bitcast <4 x i32> %{tag}_si4_0 to <4 x i32>"
                        );
                    }
                    let _ = write!(
                        out,
                        "  %{tag}_sv16 = bitcast <4 x i32> %{tag}_si4 to <8 x i16>\n  \
                         %{tag}_sh0 = shufflevector <8 x i16> %{tag}_sv16, <8 x i16> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>\n  \
                         %{tag}_sh1 = shufflevector <8 x i16> %{tag}_sv16, <8 x i16> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>\n"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "  %{tag}_vraw = load <8 x {gt}>, ptr addrspace(1) %{tag}_vp, align {va}"
                    );
                    emit_vec8_decode(out, &tag, elem, st);
                    let _ = writeln!(out, "  br label %{tag}_end\n{tag}_scl:");
                    for e in 0..8 {
                        let v = format!("{tag}_e{e}");
                        let _ = write!(
                            out,
                            "  %{v}_kl = add i32 {kq}, {e}\n  %{v}_k = add i32 {kbase}, %{v}_kl\n  \
                             %{v}_kok = icmp ult i32 %{v}_k, %k\n  %{v}_ok = and i1 {line_ok}, %{v}_kok\n  \
                             %{v}_k64 = zext i32 %{v}_k to i64\n  %{v}_ic = add i64 {line_ld}, %{v}_k64\n  \
                             %{v}_ks = mul i64 %{v}_k64, {ld}\n  %{v}_is = add i64 %{v}_ks, {gidx}\n"
                        );
                        if op == "a" {
                            let _ = writeln!(out, "  %{v}_i0 = select i1 {tr}, i64 %{v}_ic, i64 %{v}_is");
                        } else {
                            let _ = writeln!(out, "  %{v}_i0 = select i1 {tr}, i64 %{v}_is, i64 %{v}_ic");
                        }
                        let _ = write!(
                            out,
                            "  %{v}_i1 = add i64 %{v}_i0, {off}\n  %{v}_i = select i1 %{v}_ok, i64 %{v}_i1, i64 {off}\n  \
                             %{v}_p = getelementptr inbounds {gt}, ptr addrspace(1) {base}, i64 %{v}_i\n  \
                             %{v}_ld = load {gt}, ptr addrspace(1) %{v}_p, align {ga}\n"
                        );
                        let dec = format!("%{v}_dec");
                        emit_decode_to_lds_elem(out, &dec, &format!("%{v}_ld"), elem);
                        let _ = writeln!(out, "  %{v}_val = select i1 %{v}_ok, {st} {dec}, {st} {zero}");
                    }
                    for half in 0..2 {
                        let h = format!("{tag}_s{half}");
                        let _ = writeln!(
                            out,
                            "  %{h}_v0 = insertelement <4 x {st}> poison, {st} %{tag}_e{}_val, i32 0",
                            4 * half
                        );
                        for lane in 1..4 {
                            let dst = if lane == 3 {
                                format!("%{tag}_sh{half}")
                            } else {
                                format!("%{h}_v{lane}")
                            };
                            let _ = writeln!(
                                out,
                                "  {dst} = insertelement <4 x {st}> %{h}_v{}, {st} %{tag}_e{}_val, i32 {lane}",
                                lane - 1,
                                4 * half + lane
                            );
                        }
                    }
                }
                let _ = write!(
                    out,
                    "  br label %{tag}_end\n\
                     {tag}_end:\n  %{tag}h0_v3 = phi <4 x {st}> [ zeroinitializer, %{cur_lbl} ], [ %{tag}_vh0, %{tag}_vec ], [ %{tag}_sh0, %{tag}_scl ]\n  \
                     %{tag}h1_v3 = phi <4 x {st}> [ zeroinitializer, %{cur_lbl} ], [ %{tag}_vh1, %{tag}_vec ], [ %{tag}_sh1, %{tag}_scl ]\n"
                );
                cur_lbl = format!("{tag}_end");
            }
        }
    };
    let emit_lds_store = |out: &mut String, pfx: &str, buf_off: &str| {
        for op in ["a", "b"] {
            for c in 0..chunks {
                for half in 0..2 {
                    let h = format!("{pfx}{op}c{c}h{half}");
                    let _ = write!(
                        out,
                        "  %{h}_si0 = add i32 %{op}{c}_st_idx, {buf_off}\n  %{h}_si = add i32 %{h}_si0, {}\n  \
                         %{h}_sp = getelementptr inbounds {st}, ptr addrspace(3) @{name}.lds_{op}, i32 %{h}_si\n  \
                         store <4 x {st}> %{h}_v3, ptr addrspace(3) %{h}_sp, align 8\n",
                        4 * half
                    );
                }
            }
        }
    };
    let barrier = "  fence syncscope(\"workgroup\") release\n  call void @llvm.amdgcn.s.barrier()\n  \
                   fence syncscope(\"workgroup\") acquire\n";

    emit_stage(out, "p", "0");
    emit_lds_store(out, "p", "0");
    out.push_str(barrier);
    out.push_str("  br label %pro_end\npro_end:\n  br label %kloop\n\nkloop:\n");
    out.push_str("  %k0 = phi i32 [ 0, %pro_end ], [ %k0n, %kbody_end ]\n");
    out.push_str("  %buf = phi i32 [ 0, %pro_end ], [ %bufn, %kbody_end ]\n");
    for mi in 0..sub_m {
        for ni in 0..sub_n {
            let _ = writeln!(
                out,
                "  %acc{mi}{ni} = phi <{acc_lanes} x float> [ zeroinitializer, %pro_end ], [ %n{mi}{ni}, %kbody_end ]"
            );
        }
    }
    out.push_str("  %kdone = icmp uge i32 %k0, %k\n  br i1 %kdone, label %epi, label %kbody\n\nkbody:\n");
    let _ = writeln!(out, "  %k0n = add i32 %k0, {bk_tile}");
    emit_stage(out, "n", "%k0n");
    let _ = writeln!(out, "  %buf_off = mul i32 %buf, {lds_buf_elems}");

    let (frag_lanes, intr, opty, has_mfma_imm, k_steps) = if use_native_fp8 {
        match arch {
            MatrixArch::CdnaMfma => (
                4u32,
                format!(
                    "llvm.amdgcn.mfma.f32.16x16x32.{}.{}",
                    crate::tile_m8::fp8_intr_fmt(spec.a_elem),
                    crate::tile_m8::fp8_intr_fmt(spec.b_elem)
                ),
                "i64".to_owned(),
                true,
                vec![0u32, 16u32], // i16 offsets (0B, 32B) in 64-byte FP8 slab
            ),
            MatrixArch::Gfx12Wmma => (
                4u32,
                format!(
                    "llvm.amdgcn.wmma.f32.16x16x16.{}.{}.v8f32.v2i32",
                    crate::tile_m8::fp8_intr_fmt(spec.a_elem),
                    crate::tile_m8::fp8_intr_fmt(spec.b_elem)
                ),
                "<2 x i32>".to_owned(),
                false,
                vec![0u32, 8u32, 16u32, 24u32], // i16 offsets (0B, 16B, 32B, 48B) in 64-byte FP8 slab
            ),
            MatrixArch::Gfx11Wmma => unreachable!(),
        }
    } else {
        let frag_l = match arch {
            MatrixArch::CdnaMfma => 4u32,
            MatrixArch::Gfx11Wmma => 16u32,
            MatrixArch::Gfx12Wmma => 8u32,
        };
        let (intr_s, opty_s, imm) = match (arch, spec.mfma) {
            (MatrixArch::CdnaMfma, MfmaKind::F16) => {
                ("llvm.amdgcn.mfma.f32.16x16x16f16", "<4 x half>", true)
            }
            (MatrixArch::CdnaMfma, MfmaKind::Bf16(Bf16OperandAbi::I16)) => {
                ("llvm.amdgcn.mfma.f32.16x16x16bf16.1k", "<4 x i16>", true)
            }
            (MatrixArch::CdnaMfma, MfmaKind::Bf16(Bf16OperandAbi::Bfloat)) => {
                ("llvm.amdgcn.mfma.f32.16x16x16bf16.1k", "<4 x bfloat>", true)
            }
            (MatrixArch::Gfx11Wmma, MfmaKind::F16) => {
                ("llvm.amdgcn.wmma.f32.16x16x16.f16", "<16 x half>", false)
            }
            (MatrixArch::Gfx11Wmma, MfmaKind::Bf16(Bf16OperandAbi::I16)) => {
                ("llvm.amdgcn.wmma.f32.16x16x16.bf16", "<16 x i16>", false)
            }
            (MatrixArch::Gfx11Wmma, MfmaKind::Bf16(Bf16OperandAbi::Bfloat)) => {
                ("llvm.amdgcn.wmma.f32.16x16x16.bf16", "<16 x bfloat>", false)
            }
            (MatrixArch::Gfx12Wmma, MfmaKind::F16) => {
                ("llvm.amdgcn.wmma.f32.16x16x16.f16", "<8 x half>", false)
            }
            (MatrixArch::Gfx12Wmma, MfmaKind::Bf16(Bf16OperandAbi::I16)) => {
                ("llvm.amdgcn.wmma.f32.16x16x16.bf16", "<8 x i16>", false)
            }
            (MatrixArch::Gfx12Wmma, MfmaKind::Bf16(Bf16OperandAbi::Bfloat)) => {
                ("llvm.amdgcn.wmma.f32.16x16x16.bf16", "<8 x bfloat>", false)
            }
        };
        (frag_l, intr_s.to_owned(), opty_s.to_owned(), imm, vec![0u32, 16u32])
    };
    let bfloat = !use_native_fp8 && matches!(spec.mfma, MfmaKind::Bf16(Bf16OperandAbi::Bfloat));
    let last_ks = *k_steps.last().expect("non-empty k_steps");
    let mut cur: Vec<String> = (0..sub_m)
        .flat_map(|mi| (0..sub_n).map(move |ni| format!("%acc{mi}{ni}")))
        .collect();
    for &ks in &k_steps {
        for (op, count) in [("a", sub_m), ("b", sub_n)] {
            for idx in 0..count {
                let tag = format!("{op}{idx}");
                let f = format!("{tag}k{ks}");
                let _ = write!(
                    out,
                    "  %{f}_i0 = add i32 %{tag}_idx, %buf_off\n  %{f}_i = add i32 %{f}_i0, {ks}\n  \
                     %{f}_fp = getelementptr inbounds {st}, ptr addrspace(3) @{name}.lds_{op}, i32 %{f}_i\n  \
                     %{f}_f = load <{frag_lanes} x {st}>, ptr addrspace(3) %{f}_fp, align 8\n"
                );
                if use_native_fp8 || bfloat {
                    let _ = writeln!(
                        out,
                        "  %{f}_fb = bitcast <{frag_lanes} x {st}> %{f}_f to {opty}"
                    );
                }
            }
        }
        let frag = |op: &str, idx: u32| {
            if use_native_fp8 || bfloat {
                format!("%{op}{idx}k{ks}_fb")
            } else {
                format!("%{op}{idx}k{ks}_f")
            }
        };
        for mi in 0..sub_m {
            for ni in 0..sub_n {
                let slot = (mi * sub_n + ni) as usize;
                let dst = if ks == last_ks {
                    format!("%n{mi}{ni}")
                } else {
                    format!("%m{ks}_{mi}{ni}")
                };
                if has_mfma_imm {
                    let _ = writeln!(
                        out,
                        "  {dst} = call <{acc_lanes} x float> @{intr}({opty} {}, {opty} {}, <{acc_lanes} x float> {}, i32 0, i32 0, i32 0)",
                        frag("a", mi),
                        frag("b", ni),
                        cur[slot]
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "  {dst} = call <{acc_lanes} x float> @{intr}({opty} {}, {opty} {}, <{acc_lanes} x float> {})",
                        frag("a", mi),
                        frag("b", ni),
                        cur[slot]
                    );
                }
                cur[slot] = dst;
            }
        }
    }
    out.push_str("  %bufn = xor i32 %buf, 1\n");
    let _ = writeln!(out, "  %nbuf_off = mul i32 %bufn, {lds_buf_elems}");
    emit_lds_store(out, "n", "%nbuf_off");
    out.push_str(barrier);
    out.push_str("  br label %kbody_end\nkbody_end:\n  br label %kloop\n\nepi:\n");
    let zero_k_pred = if spec.indirect { "%entry" } else { "%k_chk" };
    for mi in 0..sub_m {
        for ni in 0..sub_n {
            let _ = writeln!(
                out,
                "  %f{mi}{ni} = phi <{acc_lanes} x float> [ zeroinitializer, {zero_k_pred} ], [ %acc{mi}{ni}, %kloop ]"
            );
        }
    }
    let lane_row_shift = match arch {
        MatrixArch::CdnaMfma => 2u32,
        MatrixArch::Gfx11Wmma => 0u32,
        MatrixArch::Gfx12Wmma => 3u32,
    };
    let _ = write!(
        out,
        "  %beta_nz = fcmp une float %beta, 0.0\n\
         \x20 %row_w = add i32 %row_base, %wm\n\
         \x20 %col_w = add i32 %col_base, %wn\n\
         \x20 %lrow_off = shl i32 %lg, {lane_row_shift}\n"
    );
    if spec.is_lt {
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
             \x20 %is_gelu = icmp eq i32 %act, 2\n",
        );
    } else {
        let is_bf16 = matches!(spec.mfma, MfmaKind::Bf16(_));
        let _ = writeln!(
            out,
            "  %of32 = icmp ne i32 %out_f32, 0\n  %obf16 = icmp eq i32 %out_f32, {}",
            if is_bf16 { "0" } else { "2" }
        );
    }

    let mut first = true;
    let mut prev_next = String::new();
    for mi in 0..sub_m {
        for ni in 0..sub_n {
            let acc = format!("{mi}{ni}");
            let tm = mi * 16;
            let tn = ni * 16;
            for e in 0..acc_lanes {
                let t = format!("{acc}_{e}");
                if !first {
                    let _ = writeln!(out, "{prev_next}:");
                }
                first = false;
                let elem_row_off = match arch {
                    MatrixArch::Gfx11Wmma => tm + 2 * e,
                    MatrixArch::CdnaMfma | MatrixArch::Gfx12Wmma => tm + e,
                };
                emit_epilogue_elem(out, &t, &acc, acc_lanes, e, elem_row_off, tn, spec.is_lt);
                prev_next = format!("nx{t}");
            }
        }
    }
    let _ = writeln!(out, "{prev_next}:\n  ret void\n}}\n");
}

#[allow(clippy::too_many_arguments)]
fn emit_epilogue_elem(
    out: &mut String,
    t: &str,
    acc: &str,
    acc_lanes: u32,
    e: u32,
    roff: u32,
    tn: u32,
    is_lt: bool,
) {
    let _ = write!(
        out,
        "  %r{t}a = add i32 %row_w, {roff}\n  %r{t} = add i32 %r{t}a, %lrow_off\n  \
         %c{t}a = add i32 %col_w, {tn}\n  %c{t} = add i32 %c{t}a, %l16\n  \
         %rok{t} = icmp ult i32 %r{t}, %m\n  %cok{t} = icmp ult i32 %c{t}, %n\n  \
         %ok{t} = and i1 %rok{t}, %cok{t}\n  br i1 %ok{t}, label %st{t}, label %nx{t}\n\
         st{t}:\n  %v{t}r = extractelement <{acc_lanes} x float> %f{acc}, i32 {e}\n  \
         %v{t}0 = fmul float %v{t}r, %alpha\n  %r{t}64 = zext i32 %r{t} to i64\n  \
         %c{t}64 = zext i32 %c{t} to i64\n  %ci{t}a = mul i64 %c{t}64, %ldc64\n  \
         %ci{t}b = add i64 %ci{t}a, %r{t}64\n  %ci{t} = add i64 %ci{t}b, %c_off\n  \
         br i1 %beta_nz, label %bl{t}, label %ba{t}\n\
         bl{t}:\n  br i1 %of32, label %blf{t}, label %bl16_{t}\n\
         blf{t}:\n  %pbf{t} = getelementptr inbounds float, ptr addrspace(1) %C, i64 %ci{t}\n  \
         %obf{t} = load float, ptr addrspace(1) %pbf{t}, align 4\n  br label %bm{t}\n\
         bl16_{t}:\n  %pb16_{t} = getelementptr inbounds i16, ptr addrspace(1) %C, i64 %ci{t}\n  \
         %ob16_{t} = load i16, ptr addrspace(1) %pb16_{t}, align 2\n  \
         %obh{t} = bitcast i16 %ob16_{t} to half\n  %obhf{t} = fpext half %obh{t} to float\n  \
         %obbf{t} = call float @__amda_bf16_to_f32(i16 %ob16_{t})\n  \
         %ob16f{t} = select i1 %obf16, float %obbf{t}, float %obhf{t}\n  br label %bm{t}\n\
         bm{t}:\n  %oldc{t} = phi float [ %obf{t}, %blf{t} ], [ %ob16f{t}, %bl16_{t} ]\n  \
         %vb{t} = call float @llvm.fma.f32(float %beta, float %oldc{t}, float %v{t}0)\n  br label %ba{t}\n\
         ba{t}:\n  %v{t}1 = phi float [ %v{t}0, %st{t} ], [ %vb{t}, %bm{t} ]\n"
    );
    let val_reg = if is_lt {
        let _ = write!(
            out,
            "  br i1 %has_bias, label %bi{t}, label %ac{t}\n\
             bi{t}:\n  %bix{t} = select i1 %bi_col, i32 %c{t}, i32 %r{t}\n  \
             %bix64_{t} = zext i32 %bix{t} to i64\n  \
             br i1 %bi_16, label %bi16_{t}, label %bif{t}\n\
             bi16_{t}:\n  %bp16_{t} = getelementptr inbounds i16, ptr addrspace(1) %bias_ptr, i64 %bix64_{t}\n  \
             %bv16_{t} = load i16, ptr addrspace(1) %bp16_{t}, align 2\n  \
             %bvh{t} = bitcast i16 %bv16_{t} to half\n  %bvhf{t} = fpext half %bvh{t} to float\n  \
             %bvbf{t} = call float @__amda_bf16_to_f32(i16 %bv16_{t})\n  \
             %bv16f{t} = select i1 %bi_bf16, float %bvbf{t}, float %bvhf{t}\n  br label %bim{t}\n\
             bif{t}:\n  %bp_f{t} = getelementptr inbounds float, ptr addrspace(1) %bias_ptr, i64 %bix64_{t}\n  \
             %bv_f{t} = load float, ptr addrspace(1) %bp_f{t}, align 4\n  br label %bim{t}\n\
             bim{t}:\n  %bval{t} = phi float [ %bv16f{t}, %bi16_{t} ], [ %bv_f{t}, %bif{t} ]\n  \
             %vbi{t} = fadd float %v{t}1, %bval{t}\n  br label %ac{t}\n\
             ac{t}:\n  %v{t}2 = phi float [ %v{t}1, %ba{t} ], [ %vbi{t}, %bim{t} ]\n  \
             %vr{t} = call float @llvm.maxnum.f32(float %v{t}2, float 0.0)\n  \
             %v{t}3 = select i1 %is_relu, float %vr{t}, float %v{t}2\n  \
             br i1 %is_gelu, label %ge{t}, label %wr{t}\n\
             ge{t}:\n  %vg{t} = call float @__amda_gelu_tanh(float %v{t}3)\n  br label %wr{t}\n\
             wr{t}:\n  %v{t}f = phi float [ %v{t}3, %ac{t} ], [ %vg{t}, %ge{t} ]\n"
        );
        format!("%v{t}f")
    } else {
        format!("%v{t}1")
    };
    let _ = write!(
        out,
        "  br i1 %of32, label %sf{t}, label %s16_{t}\n\
         sf{t}:\n  %pf{t} = getelementptr inbounds float, ptr addrspace(1) %C, i64 %ci{t}\n  \
         store float {val_reg}, ptr addrspace(1) %pf{t}, align 4\n  br label %nx{t}\n\
         s16_{t}:\n  %p16_{t} = getelementptr inbounds i16, ptr addrspace(1) %C, i64 %ci{t}\n  \
         %hh{t} = fptrunc float {val_reg} to half\n  %hhi{t} = bitcast half %hh{t} to i16\n  \
         %hbi{t} = call i16 @__amda_f32_to_bf16(float {val_reg})\n  \
         %o16_{t} = select i1 %obf16, i16 %hbi{t}, i16 %hhi{t}\n  \
         store i16 %o16_{t}, ptr addrspace(1) %p16_{t}, align 2\n  br label %nx{t}\n"
    );
    let _ = GlobalElem::F16.suffix();
}

/// Emits a CDNA Wave64 vectorized GEMV (`OP_T x OP_N`, `n <= 8`, 4 Wave64s = 4 rows/workgroup).
fn emit_gemv_tn_kernel(out: &mut String, name: &str, elem: GlobalElem) {
    debug_assert!(matches!(elem, GlobalElem::F16 | GlobalElem::Bf16));
    let gt = elem.global_ty();
    let is_bf16 = elem == GlobalElem::Bf16;
    let _ = writeln!(
        out,
        "@{name}.lds = internal addrspace(3) global [32 x float] undef, align 16\n\
         define amdgpu_kernel void @{name}(ptr addrspace(1) %A, ptr addrspace(1) %B, ptr addrspace(1) %C, \
         i32 %m, i32 %n, i32 %k, i32 %lda, i32 %ldb, i32 %ldc, i64 %sa, i64 %sb, i64 %sc, \
         i32 %ta, i32 %tb, float %alpha_in, float %beta, i32 %out_f32) #0 {{"
    );
    let _ = write!(
        out,
        "entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %bz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %wave = lshr i32 %tid, 6\n\
         \x20 %lane = and i32 %tid, 63\n\
         \x20 %row_b = shl i32 %bx, 2\n\
         \x20 %row = add i32 %row_b, %wave\n\
         \x20 %row_ok = icmp ult i32 %row, %m\n\
         \x20 %k_pos = icmp ugt i32 %k, 0\n\
         \x20 %bz64 = zext i32 %bz to i64\n\
         \x20 %a_off = mul i64 %bz64, %sa\n\
         \x20 %b_off = mul i64 %bz64, %sb\n\
         \x20 %c_off = mul i64 %bz64, %sc\n\
         \x20 %lda64 = zext i32 %lda to i64\n\
         \x20 %ldb64 = zext i32 %ldb to i64\n\
         \x20 %ldc64 = zext i32 %ldc to i64\n"
    );
    for j in 0..8 {
        let _ = writeln!(out, "  %cok{j} = icmp ugt i32 %n, {j}");
    }
    out.push_str("  %active = and i1 %row_ok, %k_pos\n  br i1 %active, label %kprep, label %red\n\nkprep:\n");
    out.push_str(
        "  %row64 = zext i32 %row to i64\n\
         \x20 %ar_ld = mul i64 %row64, %lda64\n\
         \x20 %a_base = add i64 %ar_ld, %a_off\n",
    );
    for j in 0..8 {
        let _ = writeln!(
            out,
            "  %bj{j}_ld = mul i64 %ldb64, {j}\n  %b_base{j} = add i64 %bj{j}_ld, %b_off"
        );
    }
    out.push_str(
        "  %a_pi = ptrtoint ptr addrspace(1) %A to i64\n\
         \x20 %b_pi = ptrtoint ptr addrspace(1) %B to i64\n\
         \x20 %ab_or = or i64 %a_pi, %b_pi\n\
         \x20 %ab_m = and i64 %ab_or, 15\n\
         \x20 %ab_ok = icmp eq i64 %ab_m, 0\n\
         \x20 %ld_or = or i32 %lda, %ldb\n\
         \x20 %ld_m = and i32 %ld_or, 7\n\
         \x20 %ld_ok = icmp eq i32 %ld_m, 0\n\
         \x20 %of_or = or i64 %a_off, %b_off\n\
         \x20 %of_m = and i64 %of_or, 7\n\
         \x20 %of_ok = icmp eq i64 %of_m, 0\n\
         \x20 %vc0 = and i1 %ab_ok, %ld_ok\n\
         \x20 %vec_cfg = and i1 %vc0, %of_ok\n\
         \x20 %k_vlim = and i32 %k, -8\n\
         \x20 %has_v = icmp uge i32 %k_vlim, 8\n\
         \x20 %do_vec = and i1 %vec_cfg, %has_v\n\
         \x20 %lane8 = shl i32 %lane, 3\n\
         \x20 br i1 %do_vec, label %vloop, label %sinit\n\nvloop:\n\
         \x20 %kv = phi i32 [ %lane8, %kprep ], [ %kvn, %vnext ]\n",
    );
    for j in 0..8 {
        let _ = writeln!(out, "  %va{j} = phi float [ 0.0, %kprep ], [ %van{j}, %vnext ]");
    }
    out.push_str(
        "  %vcont = icmp ult i32 %kv, %k_vlim\n\
         \x20 br i1 %vcont, label %vbody, label %sinit\n\nvbody:\n\
         \x20 %kv64 = zext i32 %kv to i64\n\
         \x20 %ai = add i64 %a_base, %kv64\n\
         \x20 %ap = getelementptr inbounds ",
    );
    let _ = writeln!(
        out,
        "{gt}, ptr addrspace(1) %A, i64 %ai\n  %av = load <8 x {gt}>, ptr addrspace(1) %ap, align 16"
    );
    for e in 0..8 {
        let _ = writeln!(out, "  %ae{e} = extractelement <8 x {gt}> %av, i32 {e}");
        if is_bf16 {
            let _ = writeln!(out, "  %af{e} = call float @__amda_bf16_to_f32(i16 %ae{e})");
        } else {
            let _ = writeln!(out, "  %af{e} = fpext half %ae{e} to float");
        }
    }
    let mut vcur_lbl = "vbody".to_owned();
    for j in 0..8 {
        let _ = write!(
            out,
            "  br i1 %cok{j}, label %vb{j}, label %vm{j}\n\
             vb{j}:\n  %bi{j} = add i64 %b_base{j}, %kv64\n  \
             %bp{j} = getelementptr inbounds {gt}, ptr addrspace(1) %B, i64 %bi{j}\n  \
             %bv{j} = load <8 x {gt}>, ptr addrspace(1) %bp{j}, align 16\n"
        );
        let mut cur_acc = format!("%va{j}");
        for e in 0..8 {
            let _ = writeln!(out, "  %be{j}_{e} = extractelement <8 x {gt}> %bv{j}, i32 {e}");
            if is_bf16 {
                let _ = writeln!(out, "  %bf{j}_{e} = call float @__amda_bf16_to_f32(i16 %be{j}_{e})");
            } else {
                let _ = writeln!(out, "  %bf{j}_{e} = fpext half %be{j}_{e} to float");
            }
            let nxt = format!("%vf{j}_{e}");
            let _ = writeln!(
                out,
                "  {nxt} = call float @llvm.fma.f32(float %af{e}, float %bf{j}_{e}, float {cur_acc})"
            );
            cur_acc = nxt;
        }
        let _ = write!(
            out,
            "  br label %vm{j}\n\
             vm{j}:\n  %van{j} = phi float [ %va{j}, %{vcur_lbl} ], [ {cur_acc}, %vb{j} ]\n"
        );
        vcur_lbl = format!("vm{j}");
    }
    out.push_str(
        "  br label %vnext\nvnext:\n  %kvn = add i32 %kv, 512\n  br label %vloop\n\nsinit:\n\
         \x20 %ks_base = phi i32 [ 0, %kprep ], [ %k_vlim, %vloop ]\n",
    );
    for j in 0..8 {
        let _ = writeln!(out, "  %sa0_{j} = phi float [ 0.0, %kprep ], [ %va{j}, %vloop ]");
    }
    out.push_str(
        "  %ks0 = add i32 %ks_base, %lane\n  br label %sloop\n\nsloop:\n\
         \x20 %ks = phi i32 [ %ks0, %sinit ], [ %ksn, %snext ]\n",
    );
    for j in 0..8 {
        let _ = writeln!(out, "  %sa{j} = phi float [ %sa0_{j}, %sinit ], [ %san{j}, %snext ]");
    }
    let _ = write!(
        out,
        "  %scont = icmp ult i32 %ks, %k\n  br i1 %scont, label %sbody, label %red\n\nsbody:\n\
         \x20 %ks64 = zext i32 %ks to i64\n  %sai = add i64 %a_base, %ks64\n  \
         %sap = getelementptr inbounds {gt}, ptr addrspace(1) %A, i64 %sai\n  \
         %sal = load {gt}, ptr addrspace(1) %sap, align 2\n"
    );
    if is_bf16 {
        out.push_str("  %saf = call float @__amda_bf16_to_f32(i16 %sal)\n");
    } else {
        out.push_str("  %saf = fpext half %sal to float\n");
    }
    let mut scur_lbl = "sbody".to_owned();
    for j in 0..8 {
        let _ = write!(
            out,
            "  br i1 %cok{j}, label %sb{j}, label %sm{j}\n\
             sb{j}:\n  %sbi{j} = add i64 %b_base{j}, %ks64\n  \
             %sbp{j} = getelementptr inbounds {gt}, ptr addrspace(1) %B, i64 %sbi{j}\n  \
             %sbl{j} = load {gt}, ptr addrspace(1) %sbp{j}, align 2\n"
        );
        if is_bf16 {
            let _ = writeln!(out, "  %sbf{j} = call float @__amda_bf16_to_f32(i16 %sbl{j})");
        } else {
            let _ = writeln!(out, "  %sbf{j} = fpext half %sbl{j} to float");
        }
        let _ = write!(
            out,
            "  %sfma{j} = call float @llvm.fma.f32(float %saf, float %sbf{j}, float %sa{j})\n  \
             br label %sm{j}\n\
             sm{j}:\n  %san{j} = phi float [ %sa{j}, %{scur_lbl} ], [ %sfma{j}, %sb{j} ]\n"
        );
        scur_lbl = format!("sm{j}");
    }
    out.push_str("  br label %snext\nsnext:\n  %ksn = add i32 %ks, 64\n  br label %sloop\n\nred:\n");
    for j in 0..8 {
        let _ = writeln!(out, "  %r0_{j} = phi float [ 0.0, %entry ], [ %sa{j}, %sloop ]");
    }
    // Sub-warp butterfly reduction across lanes 0..31 and 32..63 via ds_swizzle_b32.
    for j in 0..8 {
        let mut cur = format!("%r0_{j}");
        for (step, mask) in [(16, 16415), (8, 8223), (4, 4127), (2, 2079), (1, 1055)] {
            let _ = write!(
                out,
                "  %ri{j}_{step} = bitcast float {cur} to i32\n  \
                 %sw{j}_{step} = call i32 @llvm.amdgcn.ds.swizzle(i32 %ri{j}_{step}, i32 {mask})\n  \
                 %rf{j}_{step} = bitcast i32 %sw{j}_{step} to float\n  \
                 %rs{j}_{step} = fadd float {cur}, %rf{j}_{step}\n"
            );
            cur = format!("%rs{j}_{step}");
        }
    }
    let _ = write!(
        out,
        "  %w8 = shl i32 %wave, 3\n  %is_l32 = icmp eq i32 %lane, 32\n  \
         br i1 %is_l32, label %lds_wr, label %lds_sync\n\nlds_wr:\n"
    );
    for j in 0..8 {
        let _ = write!(
            out,
            "  %lwi{j} = add i32 %w8, {j}\n  \
             %lwp{j} = getelementptr inbounds float, ptr addrspace(3) @{name}.lds, i32 %lwi{j}\n  \
             store float %rs{j}_1, ptr addrspace(3) %lwp{j}, align 4\n"
        );
    }
    let _ = write!(
        out,
        "  br label %lds_sync\n\nlds_sync:\n\
         \x20 fence syncscope(\"workgroup\") release\n\
         \x20 call void @llvm.amdgcn.s.barrier()\n\
         \x20 fence syncscope(\"workgroup\") acquire\n\
         \x20 %is_l0 = icmp eq i32 %lane, 0\n\
         \x20 %do_st = and i1 %is_l0, %row_ok\n\
         \x20 br i1 %do_st, label %out_pre, label %exit\n\nout_pre:\n\
         \x20 %beta_nz = fcmp une float %beta, 0.0\n\
         \x20 %of32 = icmp ne i32 %out_f32, 0\n\
         \x20 %obf16 = icmp eq i32 %out_f32, {}\n\
         \x20 %orow64 = zext i32 %row to i64\n",
        if is_bf16 { "0" } else { "2" }
    );
    let mut prev_lbl = "out_pre".to_owned();
    for j in 0..8 {
        if j > 0 {
            let _ = writeln!(out, "{prev_lbl}:");
        }
        let nxt = if j == 7 { "exit".to_owned() } else { format!("onx{j}") };
        let _ = write!(
            out,
            "  br i1 %cok{j}, label %ost{j}, label %{nxt}\n\
             ost{j}:\n  %lri{j} = add i32 %w8, {j}\n  \
             %lrp{j} = getelementptr inbounds float, ptr addrspace(3) @{name}.lds, i32 %lri{j}\n  \
             %hi{j} = load float, ptr addrspace(3) %lrp{j}, align 4\n  \
             %sum{j} = fadd float %rs{j}_1, %hi{j}\n  \
             %scv{j} = fmul float %sum{j}, %alpha_in\n  \
             %cj_ld{j} = mul i64 %ldc64, {j}\n  \
             %ci0_{j} = add i64 %cj_ld{j}, %orow64\n  \
             %ci{j} = add i64 %ci0_{j}, %c_off\n  \
             br i1 %beta_nz, label %obl{j}, label %oba{j}\n\
             obl{j}:\n  br i1 %of32, label %oblf{j}, label %obl16_{j}\n\
             oblf{j}:\n  %opbf{j} = getelementptr inbounds float, ptr addrspace(1) %C, i64 %ci{j}\n  \
             %oobf{j} = load float, ptr addrspace(1) %opbf{j}, align 4\n  br label %obm{j}\n\
             obl16_{j}:\n  %opb16_{j} = getelementptr inbounds i16, ptr addrspace(1) %C, i64 %ci{j}\n  \
             %oob16_{j} = load i16, ptr addrspace(1) %opb16_{j}, align 2\n  \
             %oobh{j} = bitcast i16 %oob16_{j} to half\n  %oobhf{j} = fpext half %oobh{j} to float\n  \
             %oobbf{j} = call float @__amda_bf16_to_f32(i16 %oob16_{j})\n  \
             %oob16f{j} = select i1 %obf16, float %oobbf{j}, float %oobhf{j}\n  br label %obm{j}\n\
             obm{j}:\n  %oold{j} = phi float [ %oobf{j}, %oblf{j} ], [ %oob16f{j}, %obl16_{j} ]\n  \
             %ovb{j} = call float @llvm.fma.f32(float %beta, float %oold{j}, float %scv{j})\n  br label %oba{j}\n\
             oba{j}:\n  %oval{j} = phi float [ %scv{j}, %ost{j} ], [ %ovb{j}, %obm{j} ]\n  \
             br i1 %of32, label %osf{j}, label %os16_{j}\n\
             osf{j}:\n  %opf{j} = getelementptr inbounds float, ptr addrspace(1) %C, i64 %ci{j}\n  \
             store float %oval{j}, ptr addrspace(1) %opf{j}, align 4\n  br label %{nxt}\n\
             os16_{j}:\n  %op16_{j} = getelementptr inbounds i16, ptr addrspace(1) %C, i64 %ci{j}\n  \
             %ohh{j} = fptrunc float %oval{j} to half\n  %ohhi{j} = bitcast half %ohh{j} to i16\n  \
             %ohbi{j} = call i16 @__amda_f32_to_bf16(float %oval{j})\n  \
             %oo16_{j} = select i1 %obf16, i16 %ohbi{j}, i16 %ohhi{j}\n  \
             store i16 %oo16_{j}, ptr addrspace(1) %op16_{j}, align 2\n  br label %{nxt}\n"
        );
        prev_lbl = nxt;
    }
    out.push_str("exit:\n  ret void\n}\n\n");
}

/// Declarative input element type for user-authored structured [`TileSpec`] programs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileElemType {
    /// IEEE FP16 (`half`).
    F16,
    /// Brain Float 16 (`bfloat16`).
    Bf16,
    /// OCP / NVIDIA `e4m3fn` 8-bit float (decoded in-register to `half`).
    Fp8E4m3,
    /// OCP / NVIDIA `e5m2` 8-bit float (decoded in-register to `half`).
    Fp8E5m2,
}

impl TileElemType {
    const fn to_global_elem(self) -> GlobalElem {
        match self {
            Self::F16 => GlobalElem::F16,
            Self::Bf16 => GlobalElem::Bf16,
            Self::Fp8E4m3 => GlobalElem::E4m3,
            Self::Fp8E5m2 => GlobalElem::E5m2,
        }
    }
}

/// Declarative tile schedule / block shape for structured [`TileSpec`] lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileShape {
    /// `64x64x32` double-buffered LDS Matrix-Core (`MFMA` / `WMMA`) tile GEMM (`18 KiB` LDS).
    Gemm64x64x32,
    /// `128x128x32` 4-quadrant double-buffered LDS Matrix-Core (`MFMA` / `WMMA`) tile GEMM (`36 KiB` LDS).
    Gemm128x128x32,
    /// Wave-cooperative vectorized `OP_T x OP_N` (`n <= 8`) GEMV (`128 B` LDS).
    GemvWave,
}

/// Structured declarative Tile IR specification (Triton / CUDA Tile style) lowered directly to
/// AMDGPU Matrix-Core (`MFMA` on CDNA, `WMMA` on RDNA3/3.5/4) LLVM IR without PTX round-tripping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileSpec {
    /// Exported kernel symbol name (e.g. `"my_fused_linear_f16"`).
    pub name: String,
    /// Workgroup tile shape and reduction schedule.
    pub shape: TileShape,
    /// LHS (`A`) matrix element format.
    pub a_elem: TileElemType,
    /// RHS (`B`) matrix element format.
    pub b_elem: TileElemType,
    /// Enable 21-arg `cublasLt` epilogue ABI (`bias`, `relu`/`gelu`, per-tensor FP8 scales).
    pub with_epilogue: bool,
}

impl TileSpec {
    /// Creates a declarative Matrix-Core Tile GEMM specification.
    pub fn gemm(
        name: impl Into<String>,
        shape: TileShape,
        a_elem: TileElemType,
        b_elem: TileElemType,
        with_epilogue: bool,
    ) -> Self {
        Self {
            name: name.into(),
            shape,
            a_elem,
            b_elem,
            with_epilogue,
        }
    }
}

/// Computes baseline [`KernelMetadata`] for a declarative [`TileSpec`] on `target`.
pub fn tile_spec_kernel_metadata(spec: &TileSpec, target: IsaTarget) -> KernelMetadata {
    let uses_lt = spec.with_epilogue
        || matches!(spec.a_elem, TileElemType::Fp8E4m3 | TileElemType::Fp8E5m2)
        || matches!(spec.b_elem, TileElemType::Fp8E4m3 | TileElemType::Fp8E5m2);
    let mut meta = match spec.shape {
        TileShape::Gemm64x64x32 => {
            if uses_lt {
                tile_lt_gemm_kernel_metadata(&spec.name)
            } else {
                tile_gemm_kernel_metadata(&spec.name)
            }
        }
        TileShape::Gemm128x128x32 => {
            if uses_lt {
                tile128_lt_gemm_kernel_metadata(&spec.name)
            } else {
                tile128_gemm_kernel_metadata(&spec.name)
            }
        }
        TileShape::GemvWave => tile_gemv_kernel_metadata(&spec.name),
    };
    meta.wavefront_size = target.native_wave_size();
    meta
}

/// Lowers a single declarative [`TileSpec`] directly into standalone `amdgcn-amd-amdhsa` LLVM IR
/// targeting `MFMA` (CDNA) or `WMMA` (RDNA3/3.5/4) with zero PTX intermediate representation.
pub fn emit_tile_spec_llvm_ir(
    spec: &TileSpec,
    target: IsaTarget,
    bf16_abi: Option<Bf16OperandAbi>,
) -> Option<String> {
    let arch = MatrixArch::from_target(target)?;
    let need_bf16 = spec.a_elem == TileElemType::Bf16 || spec.b_elem == TileElemType::Bf16;
    if need_bf16 && (!tile_bf16_supported(target) || bf16_abi.is_none()) {
        return None;
    }
    if spec.shape == TileShape::GemvWave
        && (spec.a_elem != spec.b_elem
            || matches!(spec.a_elem, TileElemType::Fp8E4m3 | TileElemType::Fp8E5m2))
    {
        return None;
    }

    let mut out = String::with_capacity(24 * 1024);
    let _ = writeln!(out, "; AMDA Declarative TileSpec Module ({target})");
    let _ = writeln!(out, "target datalayout = \"{TILE_DATALAYOUT}\"");
    let _ = writeln!(out, "target triple = \"amdgcn-amd-amdhsa\"\n");
    out.push_str(
        "declare i32 @llvm.amdgcn.workitem.id.x() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.x() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.y() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.z() #1\n\
         declare void @llvm.amdgcn.s.barrier() #2\n\
         declare i32 @llvm.amdgcn.ds.swizzle(i32, i32 immarg) #3\n\
         declare float @llvm.fma.f32(float, float, float) #1\n\
         declare float @llvm.fabs.f32(float) #1\n\
         declare float @llvm.exp2.f32(float) #1\n\
         declare float @llvm.maxnum.f32(float, float) #1\n",
    );
    match arch {
        MatrixArch::CdnaMfma => {
            out.push_str(
                "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16f16(<4 x half>, <4 x half>, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n",
            );
            if crate::tile_m8::tile_fp8_mfma_supported(target) {
                out.push_str(
                    "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.fp8.fp8(i64, i64, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n\
                     declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.fp8.bf8(i64, i64, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n\
                     declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.bf8.fp8(i64, i64, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n\
                     declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.bf8.bf8(i64, i64, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n",
                );
            }
            if let Some(abi) = bf16_abi.filter(|_| need_bf16) {
                let op_ty = match abi {
                    Bf16OperandAbi::I16 => "<4 x i16>",
                    Bf16OperandAbi::Bfloat => "<4 x bfloat>",
                };
                let _ = writeln!(
                    out,
                    "declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k({op_ty}, {op_ty}, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #3"
                );
            }
        }
        MatrixArch::Gfx11Wmma => {
            out.push_str(
                "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16(<16 x half>, <16 x half>, <8 x float>) #3\n",
            );
            if let Some(abi) = bf16_abi.filter(|_| need_bf16) {
                let op_ty = match abi {
                    Bf16OperandAbi::I16 => "<16 x i16>",
                    Bf16OperandAbi::Bfloat => "<16 x bfloat>",
                };
                let _ = writeln!(
                    out,
                    "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16({op_ty}, {op_ty}, <8 x float>) #3"
                );
            }
        }
        MatrixArch::Gfx12Wmma => {
            out.push_str(
                "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16(<8 x half>, <8 x half>, <8 x float>) #3\n",
            );
            if crate::tile_m8::tile_fp8_wmma_supported(target) {
                out.push_str(
                    "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.fp8.fp8.v8f32.v2i32(<2 x i32>, <2 x i32>, <8 x float>) #3\n\
                     declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.fp8.bf8.v8f32.v2i32(<2 x i32>, <2 x i32>, <8 x float>) #3\n\
                     declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf8.fp8.v8f32.v2i32(<2 x i32>, <2 x i32>, <8 x float>) #3\n\
                     declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf8.bf8.v8f32.v2i32(<2 x i32>, <2 x i32>, <8 x float>) #3\n",
                );
            }
            if let Some(abi) = bf16_abi.filter(|_| need_bf16) {
                let op_ty = match abi {
                    Bf16OperandAbi::I16 => "<8 x i16>",
                    Bf16OperandAbi::Bfloat => "<8 x bfloat>",
                };
                let _ = writeln!(
                    out,
                    "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.bf16({op_ty}, {op_ty}, <8 x float>) #3"
                );
            }
        }
    }
    out.push('\n');
    emit_tile_helpers(&mut out);

    let uses_lt = spec.with_epilogue
        || matches!(spec.a_elem, TileElemType::Fp8E4m3 | TileElemType::Fp8E5m2)
        || matches!(spec.b_elem, TileElemType::Fp8E4m3 | TileElemType::Fp8E5m2);
    let mfma = if need_bf16 {
        MfmaKind::Bf16(bf16_abi?)
    } else {
        MfmaKind::F16
    };

    match spec.shape {
        TileShape::Gemm64x64x32 => emit_tile_kernel(
            &mut out,
            TileKernelSpec {
                name: &spec.name,
                target,
                arch,
                a_elem: spec.a_elem.to_global_elem(),
                b_elem: spec.b_elem.to_global_elem(),
                mfma,
                is_lt: uses_lt,
                indirect: false,
            },
            64,
        ),
        TileShape::Gemm128x128x32 => emit_tile_kernel(
            &mut out,
            TileKernelSpec {
                name: &spec.name,
                target,
                arch,
                a_elem: spec.a_elem.to_global_elem(),
                b_elem: spec.b_elem.to_global_elem(),
                mfma,
                is_lt: uses_lt,
                indirect: false,
            },
            128,
        ),
        TileShape::GemvWave => {
            emit_gemv_tn_kernel(&mut out, &spec.name, spec.a_elem.to_global_elem());
        }
    }

    let _ = writeln!(
        out,
        "attributes #0 = {{ \"amdgpu-flat-work-group-size\"=\"256,256\" \"target-cpu\"=\"{}\" \"target-features\"=\"{}\" \"uniform-work-group-size\"=\"true\" }}",
        target.as_str(),
        arch.target_features()
    );
    out.push_str("attributes #1 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }\n");
    out.push_str("attributes #2 = { convergent nocallback nofree nounwind willreturn }\n");
    out.push_str("attributes #3 = { convergent nocallback nofree nosync nounwind willreturn memory(none) }\n");
    out.push_str("attributes #4 = { alwaysinline nocallback nofree nosync nounwind speculatable willreturn memory(none) }\n");
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::validate_llvm_ir;

    #[test]
    fn tile_module_request_detection_handles_whitespace_and_nul() {
        assert!(is_tile_gemm_module_request(b"; AMDA_TILE_GEMM_MODULE\0"));
        assert!(is_tile_gemm_module_request(b"  \n; AMDA_TILE_GEMM_MODULE v5"));
        assert!(!is_tile_gemm_module_request(b".version 7.8"));
        assert!(!is_tile_gemm_module_request(b""));
    }

    #[test]
    fn tile_module_emits_mfma_and_wmma_tile128_gemv_and_fp8_lt_kernels() {
        assert!(emit_tile_gemm_module_llvm_ir(IsaTarget::Gfx1030, None).is_none());
        let ir = emit_tile_gemm_module_llvm_ir(IsaTarget::Gfx942, Some(Bf16OperandAbi::I16))
            .expect("gfx942 module");
        assert!(ir.contains("@llvm.amdgcn.mfma.f32.16x16x16f16"));
        assert!(ir.contains("@llvm.amdgcn.mfma.f32.16x16x16bf16.1k"));
        assert!(ir.contains("@llvm.amdgcn.mfma.f32.16x16x32.fp8.fp8"));
        assert!(ir.contains("load <8 x half>"));
        assert!(ir.contains("load <16 x i8>"));
        assert!(ir.contains(&format!("define amdgpu_kernel void @{TILE_GEMM_F16}(")));
        assert!(ir.contains(&format!("define amdgpu_kernel void @{TILE128_GEMM_F16}(")));
        assert!(ir.contains(&format!("define amdgpu_kernel void @{} (", crate::tile_m8::TILE256_GEMM_F16).replace(" (", "(")));
        assert!(ir.contains(&format!("define amdgpu_kernel void @{} (", crate::tile_m8::TILE_STREAMK_GEMM_F16).replace(" (", "(")));
        assert!(ir.contains(&format!("define amdgpu_kernel void @{TILE_GEMV_TN_F16}(")));
        assert!(ir.contains(&format!("define amdgpu_kernel void @{TILE_GEMM_BF16}(")));
        assert!(ir.contains(&format!("define amdgpu_kernel void @{TILE128_GEMM_BF16}(")));
        assert!(ir.contains(&format!("define amdgpu_kernel void @{TILE_GEMV_TN_BF16}(")));
        assert!(ir.contains("define amdgpu_kernel void @amda_tile_gemm_lt_e4m3_e4m3("));
        assert!(ir.contains("define amdgpu_kernel void @amda_tile128_gemm_lt_e4m3_e4m3("));
        assert!(ir.contains("define amdgpu_kernel void @amda_tile_gemm_lt_bf16_bf16("));
        assert!(ir.contains("define amdgpu_kernel void @amda_tile128_gemm_lt_bf16_bf16("));
        assert!(ir.contains(&format!("define amdgpu_kernel void @{TILE_GEMM_F16_BATCHED_INDIRECT}(")));
        assert!(ir.contains(&format!("define amdgpu_kernel void @{TILE_GEMM_BF16_BATCHED_INDIRECT}(")));
        validate_llvm_ir(&ir).expect("tile module validates");

        // RDNA3.5 Strix Halo (`gfx1151`) and RDNA4 (`gfx1201`) WMMA modules
        for (rdna_target, frag_str) in [
            (IsaTarget::Gfx1100, "<16 x half>"),
            (IsaTarget::Gfx1151, "<16 x half>"),
            (IsaTarget::Gfx1201, "<8 x half>"),
        ] {
            let w_ir = emit_tile_gemm_module_llvm_ir(rdna_target, Some(Bf16OperandAbi::I16))
                .expect("rdna wmma module");
            assert!(w_ir.contains("@llvm.amdgcn.wmma.f32.16x16x16.f16"));
            assert!(w_ir.contains("@llvm.amdgcn.wmma.f32.16x16x16.bf16"));
            let indirect = rdna_target == IsaTarget::Gfx1201;
            assert_eq!(w_ir.contains(TILE_GEMM_F16_BATCHED_INDIRECT), indirect);
            assert_eq!(w_ir.contains(TILE_GEMM_BF16_BATCHED_INDIRECT), indirect);
            assert_eq!(tile_gemm_aot_tag(rdna_target) != TILE_GEMM_AOT_TAG, indirect);
            assert!(w_ir.contains(frag_str));
            assert!(w_ir.contains("+wavefrontsize32,-wavefrontsize64"));
            validate_llvm_ir(&w_ir).expect("rdna wmma module validates");
            let metas =
                tile_module_kernel_metadata_list_for_target(rdna_target, Some(Bf16OperandAbi::I16));
            assert!(metas.iter().all(|m| m.wavefront_size == 32));
            for name in [TILE_GEMM_F16_BATCHED_INDIRECT, TILE_GEMM_BF16_BATCHED_INDIRECT] {
                assert_eq!(metas.iter().any(|m| m.name == name), indirect);
            }
        }

        let ir908 = emit_tile_gemm_module_llvm_ir(IsaTarget::Gfx908, Some(Bf16OperandAbi::I16))
            .expect("gfx908 module");
        assert!(!ir908.contains(TILE_GEMM_BF16));
        assert!(!ir908.contains(TILE128_GEMM_BF16));
        assert!(!ir908.contains(TILE_GEMV_TN_BF16));
        assert!(!ir908.contains("amda_tile_gemm_lt_bf16_bf16"));
        assert!(ir908.contains(TILE_GEMM_F16_BATCHED_INDIRECT));
        assert!(!ir908.contains(TILE_GEMM_BF16_BATCHED_INDIRECT));
        assert!(ir908.contains("amda_tile128_gemm_lt_e4m3_e5m2"));
        validate_llvm_ir(&ir908).expect("gfx908 tile module validates");

        let irb = emit_tile_gemm_module_llvm_ir(IsaTarget::Gfx90a, Some(Bf16OperandAbi::Bfloat))
            .expect("gfx90a module");
        assert!(irb.contains("<4 x bfloat>"));
        validate_llvm_ir(&irb).expect("bfloat tile module validates");
    }

    #[test]
    fn tile_kernel_args_match_ptx_and_lt_gemm_abis() {
        let args = tile_gemm_kernel_args();
        let offsets: Vec<u32> = args.iter().map(|a| a.offset).collect();
        assert_eq!(
            offsets,
            vec![0, 8, 16, 24, 28, 32, 36, 40, 44, 48, 56, 64, 72, 76, 80, 84, 88]
        );
        let lt_args = tile_lt_gemm_kernel_args();
        let lt_offsets: Vec<u32> = lt_args.iter().map(|a| a.offset).collect();
        assert_eq!(
            lt_offsets,
            vec![
                0, 8, 16, 24, 28, 32, 36, 40, 44, 48, 56, 64, 72, 76, 80, 84, 88, 96, 104, 112, 120
            ]
        );
        let meta = tile_gemm_kernel_metadata(TILE_GEMM_F16);
        assert_eq!(meta.kernarg_segment_size, 96);
        assert_eq!(meta.group_segment_fixed_size, 18432);
        assert_eq!(meta.symbol, "amda_tile_gemm_f16.kd");
        let meta128 = tile128_gemm_kernel_metadata(TILE128_GEMM_F16);
        assert_eq!(meta128.group_segment_fixed_size, 36864);
        let metagv = tile_gemv_kernel_metadata(TILE_GEMV_TN_F16);
        assert_eq!(metagv.group_segment_fixed_size, 128);
        assert_eq!(tile_lt_kernel_name("e4m3", "e5m2"), "amda_tile_gemm_lt_e4m3_e5m2");
        assert_eq!(
            tile128_lt_kernel_name("e4m3", "e5m2"),
            "amda_tile128_gemm_lt_e4m3_e5m2"
        );
        let bi_args = tile_batched_indirect_gemm_kernel_args();
        let bi_offsets: Vec<u32> = bi_args.iter().map(|a| a.offset).collect();
        assert_eq!(
            bi_offsets,
            vec![0, 8, 16, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64]
        );
        let meta_bi = tile_batched_indirect_gemm_kernel_metadata(TILE_GEMM_F16_BATCHED_INDIRECT);
        assert_eq!(meta_bi.kernarg_segment_size, 72);
        assert_eq!(meta_bi.group_segment_fixed_size, 18432);
    }

    #[test]
    fn declarative_tile_spec_lowers_directly_to_mfma_and_wmma_without_ptx() {
        let spec = TileSpec::gemm(
            "custom_fp8_gelu_linear",
            TileShape::Gemm128x128x32,
            TileElemType::Fp8E4m3,
            TileElemType::Fp8E4m3,
            true,
        );
        let cdna_ir = emit_tile_spec_llvm_ir(&spec, IsaTarget::Gfx942, Some(Bf16OperandAbi::I16))
            .expect("gfx942 TileSpec IR");
        assert!(cdna_ir.contains("define amdgpu_kernel void @custom_fp8_gelu_linear("));
        assert!(cdna_ir.contains("@llvm.amdgcn.mfma.f32.16x16x16f16"));
        validate_llvm_ir(&cdna_ir).expect("cdna TileSpec validates");

        let rdna_ir = emit_tile_spec_llvm_ir(&spec, IsaTarget::Gfx1151, Some(Bf16OperandAbi::I16))
            .expect("gfx1151 TileSpec IR");
        assert!(rdna_ir.contains("define amdgpu_kernel void @custom_fp8_gelu_linear("));
        assert!(rdna_ir.contains("@llvm.amdgcn.wmma.f32.16x16x16.f16"));
        validate_llvm_ir(&rdna_ir).expect("rdna TileSpec validates");

        let meta = tile_spec_kernel_metadata(&spec, IsaTarget::Gfx1151);
        assert_eq!(meta.name, "custom_fp8_gelu_linear");
        assert_eq!(meta.wavefront_size, 32);
        assert_eq!(meta.kernarg_segment_size, 128);
    }
}
