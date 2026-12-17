//! Phase 3 Surgical CDNA3 (`gfx942`) AMDGPU Assembly (`.s`) GEMM Microkernels.
//!
//! Unified 8-wave (`512` threads, `4x2` wave grid) single-buffered LDS `SIA3` + `s_setprio`
//! microkernels across 6 tile shapes (`32x32` + `16x16` MFMA), full-grid XCD Mall/L2 swizzling
//! (`n_tiles >= 64`), pair-0 global prefetch for `k_pairs=4` shapes, branchless 4-op OCP-to-FNUZ
//! FP8 SWAR, and 4-quad batched single-pass `sc0 sc1` self-cleaning Split-K:
//! * `amda_asm_gemm_256x256_{f16,bf16,e4m3_e4m3,e4m3_e5m2,e5m2_e4m3,e5m2_e5m2}`:
//!   8-wave (`512`), `32x32` MFMA, `BK=128B` SB `64 KiB` LDS (`1 WG/CU`), `228` regs.
//! * `amda_asm_gemm_256x224_{f16,bf16,e4m3_e4m3,e4m3_e5m2,e5m2_e4m3,e5m2_e5m2}`:
//!   8-wave (`512`), `16x16` MFMA, `BK=128B` SB `64 KiB` LDS (`1 WG/CU`), `248` regs.
//! * `amda_asm_gemm_256x128_{f16,bf16}`:
//!   8-wave (`512`), `16x16` MFMA, `BK=128B` SB `48 KiB` LDS (`1 WG/CU`), `168` regs.
//! * `amda_asm_gemm_128x128_{f16,bf16,e4m3_e4m3,e4m3_e5m2,e5m2_e4m3,e5m2_e5m2}`:
//!   8-wave (`512`), `16x16` MFMA, `BK=128B` SB `32 KiB` LDS (`2 WGs/CU`), `108` regs.
//! * `amda_asm_gemm_128x64_{f16,bf16}`:
//!   8-wave (`512`), `16x16` MFMA, `BK=256B` SB `48 KiB` LDS (`1 WG/CU`), `92` regs.
//! * `amda_asm_gemm_64x64_{f16,bf16}`:
//!   8-wave (`512`), `16x16` MFMA, `BK=256B` SB `32 KiB` LDS (`2 WGs/CU`), `72` regs.

use amda_elf::{KernelArgMetadata, KernelMetadata, ValueKind};
use std::fmt::Write as _;

/// Fixed kernarg buffer size in bytes for all `amda_asm_gemm_*` kernels (`120 B`).
pub const AMDA_ASM_GEMM_KERNARG_BYTES: u32 = 120;

/// Data format combination emitted as a CDNA3 `.s` GEMM kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsmGemmDtype {
    F16,
    Bf16,
    E4m3E4m3,
    E4m3E5m2,
    E5m2E4m3,
    E5m2E5m2,
}

impl AsmGemmDtype {
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::E4m3E4m3 => "e4m3_e4m3",
            Self::E4m3E5m2 => "e4m3_e5m2",
            Self::E5m2E4m3 => "e5m2_e4m3",
            Self::E5m2E5m2 => "e5m2_e5m2",
        }
    }

    pub const fn is_fp8(self) -> bool {
        matches!(
            self,
            Self::E4m3E4m3 | Self::E4m3E5m2 | Self::E5m2E4m3 | Self::E5m2E5m2
        )
    }

    pub const fn elem_bytes(self) -> u32 {
        if self.is_fp8() {
            1
        } else {
            2
        }
    }

    const fn mfma_16x16_mnemonic(self) -> &'static str {
        match self {
            Self::F16 => "v_mfma_f32_16x16x16_f16",
            Self::Bf16 => "v_mfma_f32_16x16x16bf16_1k",
            Self::E4m3E4m3 => "v_mfma_f32_16x16x32_fp8_fp8",
            Self::E4m3E5m2 => "v_mfma_f32_16x16x32_fp8_bf8",
            Self::E5m2E4m3 => "v_mfma_f32_16x16x32_bf8_fp8",
            Self::E5m2E5m2 => "v_mfma_f32_16x16x32_bf8_bf8",
        }
    }

    const fn mfma_32x32_mnemonic(self) -> &'static str {
        match self {
            Self::F16 => "v_mfma_f32_32x32x8_f16",
            Self::Bf16 => "v_mfma_f32_32x32x8bf16_1k",
            Self::E4m3E4m3 => "v_mfma_f32_32x32x16_fp8_fp8",
            Self::E4m3E5m2 => "v_mfma_f32_32x32x16_fp8_bf8",
            Self::E5m2E4m3 => "v_mfma_f32_32x32x16_bf8_fp8",
            Self::E5m2E5m2 => "v_mfma_f32_32x32x16_bf8_bf8",
        }
    }
}

/// Supported CDNA3 `.s` tile shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsmGemmShape {
    Tile256x256,
    Tile256x224,
    Tile256x128,
    Tile128x128,
    Tile128x64,
    Tile64x64,
}

impl AsmGemmShape {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Tile256x256 => "256x256",
            Self::Tile256x224 => "256x224",
            Self::Tile256x128 => "256x128",
            Self::Tile128x128 => "128x128",
            Self::Tile128x64 => "128x64",
            Self::Tile64x64 => "64x64",
        }
    }

    pub const fn bm(self) -> u32 {
        match self {
            Self::Tile256x256 | Self::Tile256x224 | Self::Tile256x128 => 256,
            Self::Tile128x128 | Self::Tile128x64 => 128,
            Self::Tile64x64 => 64,
        }
    }

    pub const fn bn(self) -> u32 {
        match self {
            Self::Tile256x256 => 256,
            Self::Tile256x224 => 224,
            Self::Tile256x128 | Self::Tile128x128 => 128,
            Self::Tile128x64 | Self::Tile64x64 => 64,
        }
    }

    const fn wave_m(self) -> u32 {
        4
    }

    const fn wave_n(self) -> u32 {
        2
    }

    pub const fn threads(self) -> u32 {
        self.wave_m() * self.wave_n() * 64
    }

    pub const fn is_32x32(self) -> bool {
        matches!(self, Self::Tile256x256)
    }

    pub const fn is_double_buffered(self) -> bool {
        false
    }

    pub const fn bk_bytes(self) -> u32 {
        match self {
            Self::Tile128x64 | Self::Tile64x64 => 256,
            Self::Tile256x256 | Self::Tile256x224 | Self::Tile256x128 | Self::Tile128x128 => 128,
        }
    }

    pub const fn bk_elems(self, dtype: AsmGemmDtype) -> u32 {
        self.bk_bytes() / dtype.elem_bytes()
    }

    pub const fn lds_stage_bytes(self) -> u32 {
        let step_rows = self.threads() / (self.bk_bytes() / 16);
        (self.bm() + self.bn().next_multiple_of(step_rows)) * self.bk_bytes()
    }

    pub const fn lds_bytes(self) -> u32 {
        let stages = if self.is_double_buffered() { 2 } else { 1 };
        self.lds_stage_bytes() * stages
    }

    const fn wave_tile_m(self) -> u32 {
        self.bm() / self.wave_m()
    }

    const fn wave_tile_n(self) -> u32 {
        self.bn() / self.wave_n()
    }

    const fn mfma_mn(self) -> u32 {
        if self.is_32x32() {
            32
        } else {
            16
        }
    }

    const fn m_subtiles(self) -> u32 {
        self.wave_tile_m() / self.mfma_mn()
    }

    const fn n_subtiles(self) -> u32 {
        self.wave_tile_n() / self.mfma_mn()
    }

    const fn acc_per_slot(self) -> u32 {
        if self.is_32x32() {
            16
        } else {
            4
        }
    }

    const fn acc_regs(self) -> u32 {
        self.m_subtiles() * self.n_subtiles() * self.acc_per_slot()
    }

    const fn k_pairs(self) -> u32 {
        if self.is_32x32() {
            // Each ds_read_b128 holds 2 32x32x8 k_steps across lg = 0..1 (32B total across lanes),
            // so BK = 64B covers k_pairs = 2 pairs (`pair * 2 + lg`).
            self.bk_bytes() / 32
        } else {
            self.bk_bytes() / 64
        }
    }

    const fn gld_slots(self) -> u32 {
        if self.is_double_buffered() {
            2
        } else {
            1
        }
    }

    const fn accum_offset(self) -> u32 {
        let chunks_per_row = self.bk_bytes() / 16;
        let step_rows = self.threads() / chunks_per_row;
        let a_chunks = self.bm() / step_rows;
        let b_chunks = self.bn().div_ceil(step_rows);
        let k_pairs = self.k_pairs();
        let gld_a_base = (3 + a_chunks + b_chunks + 2 * k_pairs).next_multiple_of(4);
        let op_base = gld_a_base + self.gld_slots() * (a_chunks + b_chunks) * 4;
        let pair_stride = (self.m_subtiles() + self.n_subtiles()) * 4;
        let cand = (op_base + 2 * pair_stride).next_multiple_of(4);
        if cand < 64 {
            64
        } else {
            cand
        }
    }
}

/// Returns the canonical symbol name for `(shape, dtype)`.
pub fn cdna3_asm_gemm_kernel_name(shape: AsmGemmShape, dtype: AsmGemmDtype) -> String {
    format!("amda_asm_gemm_{}_{}", shape.tag(), dtype.suffix())
}

/// Canonical `(shape, dtype)` variants emitted for `gfx942` (24 kernels).
pub const CDNA3_ASM_GEMM_VARIANTS: [(AsmGemmShape, AsmGemmDtype); 24] = [
    (AsmGemmShape::Tile256x256, AsmGemmDtype::F16),
    (AsmGemmShape::Tile256x256, AsmGemmDtype::Bf16),
    (AsmGemmShape::Tile256x256, AsmGemmDtype::E4m3E4m3),
    (AsmGemmShape::Tile256x256, AsmGemmDtype::E4m3E5m2),
    (AsmGemmShape::Tile256x256, AsmGemmDtype::E5m2E4m3),
    (AsmGemmShape::Tile256x256, AsmGemmDtype::E5m2E5m2),
    (AsmGemmShape::Tile256x224, AsmGemmDtype::F16),
    (AsmGemmShape::Tile256x224, AsmGemmDtype::Bf16),
    (AsmGemmShape::Tile256x224, AsmGemmDtype::E4m3E4m3),
    (AsmGemmShape::Tile256x224, AsmGemmDtype::E4m3E5m2),
    (AsmGemmShape::Tile256x224, AsmGemmDtype::E5m2E4m3),
    (AsmGemmShape::Tile256x224, AsmGemmDtype::E5m2E5m2),
    (AsmGemmShape::Tile256x128, AsmGemmDtype::F16),
    (AsmGemmShape::Tile256x128, AsmGemmDtype::Bf16),
    (AsmGemmShape::Tile128x128, AsmGemmDtype::F16),
    (AsmGemmShape::Tile128x128, AsmGemmDtype::Bf16),
    (AsmGemmShape::Tile128x128, AsmGemmDtype::E4m3E4m3),
    (AsmGemmShape::Tile128x128, AsmGemmDtype::E4m3E5m2),
    (AsmGemmShape::Tile128x128, AsmGemmDtype::E5m2E4m3),
    (AsmGemmShape::Tile128x128, AsmGemmDtype::E5m2E5m2),
    (AsmGemmShape::Tile128x64, AsmGemmDtype::F16),
    (AsmGemmShape::Tile128x64, AsmGemmDtype::Bf16),
    (AsmGemmShape::Tile64x64, AsmGemmDtype::F16),
    (AsmGemmShape::Tile64x64, AsmGemmDtype::Bf16),
];

/// Uniform 120-byte kernarg argument layout for all `amda_asm_gemm_*` kernels.
pub fn amda_asm_gemm_kernel_args() -> Vec<KernelArgMetadata> {
    const ARGS: [(&str, u32, u32, bool); 20] = [
        ("A_ptr", 0, 8, true),
        ("B_ptr", 8, 8, true),
        ("C_ptr", 16, 8, true),
        ("ws_partials", 24, 8, true),
        ("a_scale_ptr", 32, 8, true),
        ("b_scale_ptr", 40, 8, true),
        ("m", 48, 4, false),
        ("n", 52, 4, false),
        ("k", 56, 4, false),
        ("lda_bytes", 60, 4, false),
        ("ldb_bytes", 64, 4, false),
        ("ldc_elems", 68, 4, false),
        ("alpha", 72, 4, false),
        ("out_kind", 76, 4, false),
        ("split_k", 80, 4, false),
        ("flags", 84, 4, false),
        ("stride_a_bytes", 88, 8, false),
        ("stride_b_bytes", 96, 8, false),
        ("stride_c_elems", 104, 8, false),
        ("ws_flags", 112, 8, true),
    ];
    ARGS.iter()
        .map(|&(name, offset, size, is_ptr)| KernelArgMetadata {
            name: name.to_owned(),
            offset,
            size,
            value_kind: if is_ptr {
                ValueKind::GlobalBuffer
            } else {
                ValueKind::ByValue
            },
        })
        .collect()
}

/// Returns [`KernelMetadata`] entries for all `gfx942` `.s` GEMM microkernels.
pub fn cdna3_asm_gemm_kernel_metadata_list() -> Vec<KernelMetadata> {
    let args = amda_asm_gemm_kernel_args();
    CDNA3_ASM_GEMM_VARIANTS
        .iter()
        .map(|&(shape, dtype)| {
            let name = cdna3_asm_gemm_kernel_name(shape, dtype);
            KernelMetadata {
                symbol: format!("{name}.kd"),
                name,
                kernarg_segment_size: AMDA_ASM_GEMM_KERNARG_BYTES,
                group_segment_fixed_size: shape.lds_bytes(),
                private_segment_fixed_size: 0,
                wavefront_size: 64,
                max_flat_workgroup_size: shape.threads(),
                args: args.clone(),
            }
        })
        .collect()
}

/// Emits complete `gfx942` AMDGPU assembly for all [`CDNA3_ASM_GEMM_VARIANTS`].
pub fn emit_cdna3_asm_gemm_module() -> String {
    let mut out = String::with_capacity(640 * 1024);
    out.push_str(".amdgcn_target \"amdgcn-amd-amdhsa--gfx942\"\n");
    for (idx, &(shape, dtype)) in CDNA3_ASM_GEMM_VARIANTS.iter().enumerate() {
        emit_single_kernel(&mut out, idx, shape, dtype);
    }
    // Emit standard CDNA3 `s_nop 0` (`0xbf800000`) trailing prefetch cushion after `.text`.
    out.push_str("  .text\n  .p2alignl 6, 0xbf800000\n  .fill 256, 4, 0xbf800000\n");
    out
}

/// Emits `v_q = num / den` and `v_rem = num % den` (exact 32-bit unsigned div via FP64 rcp + ±1 fixup).
fn emit_vgpr_udiv_rem(
    out: &mut String,
    v_num: u32,
    v_den: u32,
    v_q: u32,
    v_rem: u32,
    t: u32,
) {
    let t0 = t;
    let t2 = t + 2;
    let t4 = t + 4;
    let _ = write!(
        out,
        "  v_cvt_f64_u32_e32 v[{t0}:{}], v{v_num}\n\
         \x20 v_cvt_f64_u32_e32 v[{t2}:{}], v{v_den}\n\
         \x20 v_rcp_f64_e32 v[{t2}:{}], v[{t2}:{}]\n\
         \x20 s_nop 1\n\
         \x20 v_mul_f64 v[{t0}:{}], v[{t0}:{}], v[{t2}:{}]\n\
         \x20 v_cvt_u32_f64_e32 v{v_q}, v[{t0}:{}]\n\
         \x20 v_mul_lo_u32 v{t4}, v{v_q}, v{v_den}\n\
         \x20 v_cmp_gt_u32_e64 s[50:51], v{t4}, v{v_num}\n\
         \x20 v_subrev_u32_e32 v{t0}, 1, v{v_q}\n\
         \x20 v_cndmask_b32_e64 v{v_q}, v{v_q}, v{t0}, s[50:51]\n\
         \x20 v_mul_lo_u32 v{t4}, v{v_q}, v{v_den}\n\
         \x20 v_sub_u32_e32 v{v_rem}, v{v_num}, v{t4}\n\
         \x20 v_cmp_ge_u32_e64 s[50:51], v{v_rem}, v{v_den}\n\
         \x20 v_add_u32_e32 v{t0}, 1, v{v_q}\n\
         \x20 v_sub_u32_e32 v{t2}, v{v_rem}, v{v_den}\n\
         \x20 v_cndmask_b32_e64 v{v_q}, v{v_q}, v{t0}, s[50:51]\n\
         \x20 v_cndmask_b32_e64 v{v_rem}, v{v_rem}, v{t2}, s[50:51]\n\
         \x20 s_nop 0\n",
        t0 + 1,
        t2 + 1,
        t2 + 1,
        t2 + 1,
        t0 + 1,
        t0 + 1,
        t2 + 1,
        t0 + 1,
    );
}

fn interleave_ops(out: &mut String, mfmas: &[String], mems: &[String]) {
    if mems.is_empty() {
        for m in mfmas {
            out.push_str(m);
        }
        return;
    }
    let span = ((mfmas.len() * 4) / 5).max(1);
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); mfmas.len()];
    for j in 0..mems.len() {
        let pos = ((j * span) / mems.len()).min(mfmas.len() - 1);
        buckets[pos].push(j);
    }
    for (i, m) in mfmas.iter().enumerate() {
        for &j in &buckets[i] {
            out.push_str(&mems[j]);
        }
        out.push_str(m);
    }
}

fn emit_fp8_swar_reg(out: &mut String, vr: u32, swar_vt0: u32) {
    let _ = write!(
        out,
        "  v_and_b32_e32 v{swar_vt0}, s53, v{vr}\n\
         \x20 v_add_u32_e32 v{swar_vt0}, s53, v{swar_vt0}\n\
         \x20 v_or_b32_e32 v{swar_vt0}, s53, v{swar_vt0}\n\
         \x20 v_and_b32_e32 v{vr}, v{swar_vt0}, v{vr}\n"
    );
}

fn emit_single_kernel(out: &mut String, kid: usize, shape: AsmGemmShape, dtype: AsmGemmDtype) {
    let name = cdna3_asm_gemm_kernel_name(shape, dtype);
    let lpfx = format!(".Lk{kid}");
    let bm = shape.bm();
    let bn = shape.bn();
    let bk_bytes = shape.bk_bytes();
    let bk_shift = bk_bytes.trailing_zeros();
    let bk_elems = shape.bk_elems(dtype);
    let bk_elems_shift = bk_elems.trailing_zeros();
    let bm_shift = bm.trailing_zeros();
    let threads = shape.threads();
    let chunks_per_row = bk_bytes / 16;
    let chunks_shift = chunks_per_row.trailing_zeros();
    let step_rows = threads / chunks_per_row;
    let a_chunks = bm / step_rows;
    let b_chunks = bn.div_ceil(step_rows);
    let total_gld = a_chunks + b_chunks;
    let b_tail_rows = bn % step_rows;
    let m_sub = shape.m_subtiles();
    let n_sub = shape.n_subtiles();
    let k_pairs = shape.k_pairs();
    let wave_m_mask = shape.wave_m() - 1;
    let wave_m_shift = shape.wave_m().trailing_zeros();
    let acc_per_slot = shape.acc_per_slot();
    let acc_regs = shape.acc_regs();
    let accum_off = shape.accum_offset();
    let total_vregs = accum_off + acc_regs;
    let sb_off = bm * bk_bytes;
    let is_32 = shape.is_32x32();

    assert!(a_chunks <= 4 && b_chunks <= 4 && k_pairs <= 4);
    let gld_a_voff_base = 2u32;
    let gld_b_voff_base = gld_a_voff_base + a_chunks;
    let rd_lds_a_base = gld_b_voff_base + b_chunks;
    let rd_lds_b_base = rd_lds_a_base + k_pairs;
    let swar_vt0 = rd_lds_b_base + k_pairs;

    let gld0_base = (swar_vt0 + 1).next_multiple_of(4);
    let gld_slot_regs = total_gld * 4;
    let op_base = gld0_base + shape.gld_slots() * gld_slot_regs;
    let pair_a_regs = m_sub * 4;
    let pair_b_regs = n_sub * 4;
    let pair_stride = pair_a_regs + pair_b_regs;
    assert!(op_base + 2 * pair_stride <= accum_off);
    assert!(accum_off.is_multiple_of(4) && accum_off >= 64 && total_vregs <= 256);

    let _ = writeln!(
        out,
        ".text\n\
         .globl {name}\n\
         .p2align 8\n\
         .type {name},@function\n\
         {name}:"
    );

    out.push_str(
        "  s_mov_b64 s[48:49], exec\n\
         \x20 s_load_dwordx8 s[16:23], s[0:1], 0x0\n\
         \x20 s_load_dwordx4 s[24:27], s[0:1], 0x20\n\
         \x20 s_load_dwordx8 s[28:35], s[0:1], 0x30\n\
         \x20 s_load_dwordx4 s[36:39], s[0:1], 0x50\n\
         \x20 s_load_dwordx4 s[40:43], s[0:1], 0x60\n\
         \x20 s_load_dwordx2 s[84:85], s[0:1], 0x70\n",
    );
    for a in 0..acc_regs {
        let _ = writeln!(out, "  v_accvgpr_write_b32 a{a}, 0");
    }
    out.push_str("  s_waitcnt lgkmcnt(0)\n");

    let _ = write!(
        out,
        "  s_cmp_eq_u32 s28, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n\
         \x20 s_cmp_eq_u32 s29, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n\
         \x20 s_cmp_eq_u32 s30, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n"
    );

    let _ = write!(
        out,
        "  s_cmp_eq_u32 s4, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_no_batch\n\
         \x20 v_mov_b32_e32 v14, s4\n\
         \x20 v_mov_b32_e32 v15, s38\n\
         \x20 v_mul_lo_u32 v16, v14, v15\n\
         \x20 v_mul_hi_u32 v17, v14, v15\n\
         \x20 v_mul_lo_u32 v18, v14, s39\n\
         \x20 v_add_u32_e32 v17, v17, v18\n\
         \x20 v_add_co_u32 v16, vcc, s16, v16\n\
         \x20 v_mov_b32_e32 v18, s17\n\
         \x20 v_addc_co_u32 v17, vcc, v18, v17, vcc\n\
         \x20 s_nop 0\n\
         \x20 v_readfirstlane_b32 s16, v16\n\
         \x20 v_readfirstlane_b32 s17, v17\n\
         \x20 v_mov_b32_e32 v15, s40\n\
         \x20 v_mul_lo_u32 v16, v14, v15\n\
         \x20 v_mul_hi_u32 v17, v14, v15\n\
         \x20 v_mul_lo_u32 v18, v14, s41\n\
         \x20 v_add_u32_e32 v17, v17, v18\n\
         \x20 v_add_co_u32 v16, vcc, s18, v16\n\
         \x20 v_mov_b32_e32 v18, s19\n\
         \x20 v_addc_co_u32 v17, vcc, v18, v17, vcc\n\
         \x20 s_nop 0\n\
         \x20 v_readfirstlane_b32 s18, v16\n\
         \x20 v_readfirstlane_b32 s19, v17\n\
         \x20 s_mov_b32 s68, 2\n\
         \x20 s_cmp_eq_u32 s35, 1\n\
         \x20 s_cselect_b32 s68, 4, s68\n\
         \x20 v_mov_b32_e32 v15, s42\n\
         \x20 v_mul_lo_u32 v16, v14, v15\n\
         \x20 v_mul_hi_u32 v17, v14, v15\n\
         \x20 v_mul_lo_u32 v18, v14, s43\n\
         \x20 v_add_u32_e32 v17, v17, v18\n\
         \x20 v_mov_b32_e32 v19, s68\n\
         \x20 v_mul_lo_u32 v20, v16, v19\n\
         \x20 v_mul_hi_u32 v21, v16, v19\n\
         \x20 v_mul_lo_u32 v22, v17, v19\n\
         \x20 v_add_u32_e32 v21, v21, v22\n\
         \x20 v_add_co_u32 v20, vcc, s20, v20\n\
         \x20 v_mov_b32_e32 v22, s21\n\
         \x20 v_addc_co_u32 v21, vcc, v22, v21, vcc\n\
         \x20 s_nop 0\n\
         \x20 v_readfirstlane_b32 s20, v20\n\
         \x20 v_readfirstlane_b32 s21, v21\n\
         {lpfx}_no_batch:\n"
    );

    let _ = write!(
        out,
        "  s_add_u32 s68, s28, {}\n\
         \x20 s_lshr_b32 s68, s68, {bm_shift}\n",
        bm - 1,
    );
    if bn.is_power_of_two() {
        let bn_shift = bn.trailing_zeros();
        let _ = write!(
            out,
            "  s_add_u32 s69, s29, {}\n\
             \x20 s_lshr_b32 s69, s69, {bn_shift}\n",
            bn - 1,
        );
    } else {
        let _ = write!(
            out,
            "  s_add_u32 s69, s29, {}\n\
             \x20 s_mov_b32 s79, {bn}\n\
             \x20 v_mov_b32_e32 v14, s69\n\
             \x20 v_mov_b32_e32 v15, s79\n",
            bn - 1,
        );
        emit_vgpr_udiv_rem(out, 14, 15, 16, 17, 18);
        out.push_str("  v_readfirstlane_b32 s69, v16\n  s_nop 1\n");
    }
    out.push_str(&format!(
        "  s_mul_i32 s70, s68, s69\n\
         \x20 s_cmp_ge_u32 s2, s70\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n"
    ));
    // XCD remap on all multi-wave/cube grids (`n_tiles >= 64`) keeps adjacent tiles on the same
    // XCD so all 8 XCD L2 caches hit instead of thrashing cross-XCD.
    let _ = write!(
        out,
        "  s_mov_b32 s71, s2\n\
         \x20 s_cmp_lt_u32 s70, 64\n\
         \x20 s_cbranch_scc1 {lpfx}_no_xcd\n\
         \x20 s_and_b32 s72, s2, 7\n\
         \x20 s_lshr_b32 s73, s2, 3\n\
         \x20 s_lshr_b32 s74, s70, 3\n\
         \x20 s_and_b32 s75, s70, 7\n\
         \x20 s_min_u32 s76, s72, s75\n\
         \x20 s_mul_i32 s77, s72, s74\n\
         \x20 s_add_u32 s77, s77, s76\n\
         \x20 s_add_u32 s71, s77, s73\n\
         {lpfx}_no_xcd:\n"
    );
    out.push_str(
        "  s_lshl_b32 s72, s68, 3\n\
         \x20 v_mov_b32_e32 v14, s71\n\
         \x20 v_mov_b32_e32 v15, s72\n",
    );
    emit_vgpr_udiv_rem(out, 14, 15, 16, 17, 18);
    out.push_str(
        "  v_readfirstlane_b32 s73, v16\n\
         \x20 v_readfirstlane_b32 s74, v17\n\
         \x20 s_lshl_b32 s75, s73, 3\n\
         \x20 s_sub_u32 s76, s69, s75\n\
         \x20 s_min_u32 s76, s76, 8\n\
         \x20 s_nop 1\n\
         \x20 v_mov_b32_e32 v14, s74\n\
         \x20 v_mov_b32_e32 v15, s76\n",
    );
    emit_vgpr_udiv_rem(out, 14, 15, 16, 17, 18);
    let _ = write!(
        out,
        "  v_readfirstlane_b32 s77, v16\n\
         \x20 v_readfirstlane_b32 s78, v17\n\
         \x20 s_nop 1\n\
         \x20 s_add_u32 s78, s75, s78\n\
         \x20 s_mul_i32 s45, s77, {bm}\n\
         \x20 s_mul_i32 s46, s78, {bn}\n"
    );

    let _ = write!(
        out,
        "  s_add_u32 s71, s30, {}\n\
         \x20 s_lshr_b32 s71, s71, {bk_elems_shift}\n\
         \x20 s_cmp_eq_u32 s71, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n\
         \x20 s_mov_b32 s44, 0\n\
         \x20 s_mov_b32 s55, 0\n\
         \x20 s_mov_b32 s56, s71\n\
         \x20 s_cmp_le_u32 s36, 1\n\
         \x20 s_cbranch_scc1 {lpfx}_sk_done\n\
         \x20 s_mov_b32 s44, s3\n\
         \x20 v_mov_b32_e32 v14, s71\n\
         \x20 v_mov_b32_e32 v15, s36\n",
        bk_elems - 1,
    );
    emit_vgpr_udiv_rem(out, 14, 15, 16, 17, 18);
    let _ = write!(
        out,
        "  v_readfirstlane_b32 s72, v16\n\
         \x20 v_readfirstlane_b32 s73, v17\n\
         \x20 s_min_u32 s74, s44, s73\n\
         \x20 s_mul_i32 s75, s44, s72\n\
         \x20 s_add_u32 s75, s75, s74\n\
         \x20 s_add_u32 s76, s44, 1\n\
         \x20 s_min_u32 s77, s76, s73\n\
         \x20 s_mul_i32 s78, s76, s72\n\
         \x20 s_add_u32 s78, s78, s77\n\
         \x20 s_cmp_ge_u32 s75, s78\n\
         \x20 s_cbranch_scc1 {lpfx}_epi\n\
         \x20 s_sub_u32 s56, s78, s75\n\
         \x20 s_lshl_b32 s55, s75, {bk_shift}\n\
         {lpfx}_sk_done:\n"
    );

    out.push_str(
        "  s_and_b32 s60, s16, -1\n\
         \x20 s_and_b32 s61, s17, 0xffff\n\
         \x20 s_mul_i32 s62, s28, s31\n\
         \x20 s_mov_b32 s63, 0x20000\n\
         \x20 s_and_b32 s64, s18, -1\n\
         \x20 s_and_b32 s65, s19, 0xffff\n\
         \x20 s_mul_i32 s66, s29, s32\n\
         \x20 s_mov_b32 s67, 0x20000\n\
         \x20 s_mov_b32 s52, 0xffff0000\n\
         \x20 s_mov_b32 s53, 0x7f7f7f7f\n\
         \x20 s_mov_b32 s58, 0x7fc00000\n",
    );

    let t0 = gld0_base;
    let t1 = gld0_base + 1;
    let t2 = gld0_base + 2;
    let t3 = gld0_base + 3;
    let chunk_mask = chunks_per_row - 1;
    if bk_bytes == 64 {
        let _ = write!(
            out,
            "  v_lshrrev_b32_e32 v{t0}, {chunks_shift}, v0\n\
             \x20 v_and_b32_e32 v{t1}, {chunk_mask}, v0\n\
             \x20 v_lshrrev_b32_e32 v{t2}, 1, v{t0}\n\
             \x20 v_and_b32_e32 v{t2}, 3, v{t2}\n\
             \x20 v_xor_b32_e32 v{t2}, v{t1}, v{t2}\n\
             \x20 v_lshlrev_b32_e32 v{t2}, 4, v{t2}\n\
             \x20 v_lshlrev_b32_e32 v{t3}, {bk_shift}, v{t0}\n\
             \x20 v_or_b32_e32 v1, v{t3}, v{t2}\n"
        );
    } else {
        let _ = write!(
            out,
            "  v_lshrrev_b32_e32 v{t0}, {chunks_shift}, v0\n\
             \x20 v_and_b32_e32 v{t1}, {chunk_mask}, v0\n\
             \x20 v_and_b32_e32 v{t2}, 7, v{t0}\n\
             \x20 v_xor_b32_e32 v{t2}, v{t1}, v{t2}\n\
             \x20 v_lshlrev_b32_e32 v{t2}, 4, v{t2}\n\
             \x20 v_lshlrev_b32_e32 v{t3}, {bk_shift}, v{t0}\n\
             \x20 v_or_b32_e32 v1, v{t3}, v{t2}\n"
        );
    }

    let _ = writeln!(out, "  v_lshlrev_b32_e32 v{t1}, 4, v{t1}");
    for c in 0..a_chunks {
        let roff = c * step_rows;
        let _ = write!(
            out,
            "  v_add_u32_e32 v{t2}, s45, v{t0}\n\
             \x20 v_add_u32_e32 v{t2}, {roff}, v{t2}\n\
             \x20 v_mul_lo_u32 v{t2}, v{t2}, s31\n\
             \x20 v_add_u32_e32 v{}, v{t2}, v{t1}\n",
            gld_a_voff_base + c
        );
    }
    for c in 0..b_chunks {
        let roff = c * step_rows;
        let _ = write!(
            out,
            "  v_add_u32_e32 v{t2}, s46, v{t0}\n\
             \x20 v_add_u32_e32 v{t2}, {roff}, v{t2}\n\
             \x20 v_mul_lo_u32 v{t2}, v{t2}, s32\n\
             \x20 v_add_u32_e32 v{}, v{t2}, v{t1}\n",
            gld_b_voff_base + c
        );
        if b_tail_rows != 0 && c + 1 == b_chunks {
            let _ = write!(
                out,
                "  v_cmp_lt_u32_e64 s[50:51], v{t0}, {b_tail_rows}\n\
                 \x20 v_mov_b32_e32 v{t3}, s66\n\
                 \x20 v_cndmask_b32_e64 v{}, v{t3}, v{}, s[50:51]\n",
                gld_b_voff_base + c,
                gld_b_voff_base + c
            );
        }
    }

    // LDS read coordinates for 16x16 (`l16, lg`) or 32x32 (`l32, lg`)
    let wtm = shape.wave_tile_m();
    let wtn = shape.wave_tile_n();
    let t4 = gld0_base + 4;
    let t5 = gld0_base + 5;
    let t6 = gld0_base + 6;
    let lane_mask = if is_32 { 31 } else { 15 };
    let lane_shift = if is_32 { 5 } else { 4 };
    let pair_mul = if is_32 { 2 } else { 4 };
    let _ = write!(
        out,
        "  v_lshrrev_b32_e32 v{t4}, 6, v0\n\
         \x20 v_and_b32_e32 v{t5}, 63, v0\n\
         \x20 v_and_b32_e32 v{t6}, {lane_mask}, v{t5}\n\
         \x20 v_lshrrev_b32_e32 v{t5}, {lane_shift}, v{t5}\n\
         \x20 v_and_b32_e32 v{t0}, {wave_m_mask}, v{t4}\n\
         \x20 v_lshrrev_b32_e32 v{t1}, {wave_m_shift}, v{t4}\n\
         \x20 s_mov_b32 s78, {wtm}\n\
         \x20 s_mov_b32 s79, {wtn}\n\
         \x20 v_mul_lo_u32 v{t0}, s78, v{t0}\n\
         \x20 v_mul_lo_u32 v{t1}, s79, v{t1}\n\
         \x20 v_add_u32_e32 v{t0}, v{t0}, v{t6}\n\
         \x20 v_add_u32_e32 v{t1}, v{t1}, v{t6}\n\
         \x20 v_lshlrev_b32_e32 v{t0}, {bk_shift}, v{t0}\n\
         \x20 v_lshlrev_b32_e32 v{t1}, {bk_shift}, v{t1}\n"
    );
    if bk_bytes == 64 {
        let _ = writeln!(
            out,
            "  v_lshrrev_b32_e32 v{t2}, 1, v{t6}\n\
             \x20 v_and_b32_e32 v{t2}, 3, v{t2}"
        );
    } else {
        let _ = writeln!(out, "  v_and_b32_e32 v{t2}, 7, v{t6}");
    }
    for pair in 0..k_pairs {
        let p_off = pair * pair_mul;
        let _ = write!(
            out,
            "  v_add_u32_e32 v{t3}, {p_off}, v{t5}\n\
             \x20 v_xor_b32_e32 v{t3}, v{t3}, v{t2}\n\
             \x20 v_lshlrev_b32_e32 v{t3}, 4, v{t3}\n\
             \x20 v_add_u32_e32 v{}, v{t0}, v{t3}\n\
             \x20 v_add_u32_e32 v{}, v{t1}, v{t3}\n",
            rd_lds_a_base + pair,
            rd_lds_b_base + pair
        );
    }

    let gld_slot_ops = |gslot: u32| -> Vec<String> {
        let base = gld0_base + gslot * gld_slot_regs;
        let mut ops = Vec::with_capacity(total_gld as usize);
        for c in 0..a_chunks {
            let vdst = base + c * 4;
            ops.push(format!(
                "  buffer_load_dwordx4 v[{vdst}:{}], v{}, s[60:63], s55 offen\n",
                vdst + 3,
                gld_a_voff_base + c
            ));
        }
        for c in 0..b_chunks {
            let vdst = base + a_chunks * 4 + c * 4;
            ops.push(format!(
                "  buffer_load_dwordx4 v[{vdst}:{}], v{}, s[64:67], s55 offen\n",
                vdst + 3,
                gld_b_voff_base + c
            ));
        }
        ops
    };

    let dsw_slot_ops = |gslot: u32, lds_base: u32, do_san: bool| -> Vec<String> {
        let base = gld0_base + gslot * gld_slot_regs;
        let mut ops = Vec::with_capacity(total_gld as usize);
        for c in 0..a_chunks {
            let vsrc = base + c * 4;
            let off = lds_base + c * step_rows * bk_bytes;
            let mut blk = String::new();
            if do_san {
                for r in 0..4u32 {
                    emit_fp8_swar_reg(&mut blk, vsrc + r, swar_vt0);
                }
            }
            let _ = writeln!(blk, "  ds_write_b128 v1, v[{vsrc}:{}] offset:{off}", vsrc + 3);
            ops.push(blk);
        }
        for c in 0..b_chunks {
            let vsrc = base + a_chunks * 4 + c * 4;
            let off = lds_base + sb_off + c * step_rows * bk_bytes;
            let mut blk = String::new();
            if do_san {
                for r in 0..4u32 {
                    emit_fp8_swar_reg(&mut blk, vsrc + r, swar_vt0);
                }
            }
            let _ = writeln!(blk, "  ds_write_b128 v1, v[{vsrc}:{}] offset:{off}", vsrc + 3);
            ops.push(blk);
        }
        ops
    };

    let dsr_stage_ops = |pair: u32, reg_slot: u32, lds_base: u32| -> Vec<String> {
        let p_reg = op_base + reg_slot * pair_stride;
        let sub_stride = shape.mfma_mn() * bk_bytes;
        let mut ops = Vec::with_capacity((m_sub + n_sub) as usize);
        for mi in 0..m_sub {
            let vdst = p_reg + mi * 4;
            let off = lds_base + mi * sub_stride;
            ops.push(format!(
                "  ds_read_b128 v[{vdst}:{}], v{} offset:{off}\n",
                vdst + 3,
                rd_lds_a_base + pair
            ));
        }
        for ni in 0..n_sub {
            let vdst = p_reg + pair_a_regs + ni * 4;
            let off = lds_base + sb_off + ni * sub_stride;
            ops.push(format!(
                "  ds_read_b128 v[{vdst}:{}], v{} offset:{off}\n",
                vdst + 3,
                rd_lds_b_base + pair
            ));
        }
        ops
    };

    let mfma_mnem = if is_32 {
        dtype.mfma_32x32_mnemonic()
    } else {
        dtype.mfma_16x16_mnemonic()
    };
    let mfma_half_ops = |reg_slot: u32, ks: u32| -> Vec<String> {
        let p_reg = op_base + reg_slot * pair_stride;
        let word_off = ks * 2;
        let mut ops = Vec::with_capacity((m_sub * n_sub) as usize);
        for mi in 0..m_sub {
            let va = p_reg + mi * 4 + word_off;
            for ni in 0..n_sub {
                let vb = p_reg + pair_a_regs + ni * 4 + word_off;
                let slot = mi * n_sub + ni;
                let acc_lo = slot * acc_per_slot;
                let acc_hi = acc_lo + acc_per_slot - 1;
                ops.push(format!(
                    "  {mfma_mnem} a[{acc_lo}:{acc_hi}], v[{va}:{}], v[{vb}:{}], a[{acc_lo}:{acc_hi}]\n",
                    va + 1,
                    vb + 1
                ));
            }
        }
        ops
    };

    // Single-buffered LDS `SIA3` K-loop pipeline:
    // * `k_pairs == 2`: M8.7 `PGR2 + SIA3` (`K+1` prefetch in prologue, `mf1` interleaves `r0[i], g2[i]`).
    // * `k_pairs == 4`: Pair-0 `gld` pipeline (`gld` in `pair 0` alongside `dsr(1,1)` -> `mf1` only `dsr(0,0)`).
    let emit_pipeline = |out: &mut String, tag: &str, do_san: bool| {
        for op in gld_slot_ops(0) {
            out.push_str(&op);
        }
        let _ = writeln!(out, "  s_add_u32 s55, s55, {bk_bytes}");
        out.push_str("  s_waitcnt vmcnt(0)\n");
        if do_san {
            for r in 0..gld_slot_regs {
                emit_fp8_swar_reg(out, gld0_base + r, swar_vt0);
            }
        }
        for op in dsw_slot_ops(0, 0, false) {
            out.push_str(&op);
        }
        out.push_str("  s_waitcnt lgkmcnt(0)\n  s_barrier\n");
        for op in dsr_stage_ops(0, 0, 0) {
            out.push_str(&op);
        }
        let _ = write!(
            out,
            "  s_cmp_eq_u32 s56, 1\n\
             \x20 s_cbranch_scc1 {lpfx}_{tag}_drain\n"
        );

        let emit_dsw_and_mf1 = |out: &mut String, last_cur: u32, tail_ops: &[String]| {
            out.push_str("  s_waitcnt lgkmcnt(0)\n  s_barrier\n  s_waitcnt vmcnt(0)\n");
            if do_san {
                for r in 0..gld_slot_regs {
                    emit_fp8_swar_reg(out, gld0_base + r, swar_vt0);
                }
            }
            out.push_str("  s_setprio 1\n");
            let mf0 = mfma_half_ops(last_cur, 0);
            let dsw = dsw_slot_ops(0, 0, false);
            interleave_ops(out, &mf0, &dsw);
            out.push_str("  s_setprio 0\n  s_waitcnt lgkmcnt(0)\n  s_barrier\n  s_setprio 1\n");
            let mf1 = mfma_half_ops(last_cur, 1);
            interleave_ops(out, &mf1, tail_ops);
            out.push_str("  s_setprio 0\n");
        };

        if k_pairs == 4 {
            let _ = writeln!(out, "{lpfx}_{tag}_loop:");
            out.push_str("  s_waitcnt lgkmcnt(0)\n  s_setprio 1\n");
            let mut mf_p0 = mfma_half_ops(0, 0);
            mf_p0.extend(mfma_half_ops(0, 1));
            let r1 = dsr_stage_ops(1, 1, 0);
            let g2 = gld_slot_ops(0);
            let mut comb_p0 = Vec::with_capacity(r1.len() + g2.len());
            for i in 0..r1.len().max(g2.len()) {
                if i < r1.len() {
                    comb_p0.push(r1[i].clone());
                }
                if i < g2.len() {
                    comb_p0.push(g2[i].clone());
                }
            }
            interleave_ops(out, &mf_p0, &comb_p0);
            out.push_str("  s_setprio 0\n");
            let _ = writeln!(out, "  s_add_u32 s55, s55, {bk_bytes}");

            for pair in 1..(k_pairs - 1) {
                let cur = pair & 1;
                let nxt = cur ^ 1;
                out.push_str("  s_waitcnt lgkmcnt(0)\n  s_setprio 1\n");
                let mut mf = mfma_half_ops(cur, 0);
                mf.extend(mfma_half_ops(cur, 1));
                let rds = dsr_stage_ops(pair + 1, nxt, 0);
                interleave_ops(out, &mf, &rds);
                out.push_str("  s_setprio 0\n");
            }
            let last_cur = (k_pairs - 1) & 1;
            let r0 = dsr_stage_ops(0, 0, 0);
            emit_dsw_and_mf1(out, last_cur, &r0);
            let _ = write!(
                out,
                "  s_sub_u32 s56, s56, 1\n\
                 \x20 s_cmp_gt_u32 s56, 1\n\
                 \x20 s_cbranch_scc1 {lpfx}_{tag}_loop\n"
            );
        } else {
            for op in gld_slot_ops(0) {
                out.push_str(&op);
            }
            let _ = write!(
                out,
                "  s_add_u32 s55, s55, {bk_bytes}\n\
                 \x20 s_sub_u32 s56, s56, 1\n\
                 \x20 s_cmp_eq_u32 s56, 1\n\
                 \x20 s_cbranch_scc1 {lpfx}_{tag}_penult\n\
                 \x20 s_sub_u32 s56, s56, 1\n"
            );

            let emit_body_tail = |out: &mut String, do_gld: bool| {
                for pair in 0..(k_pairs - 1) {
                    let cur = pair & 1;
                    let nxt = cur ^ 1;
                    out.push_str("  s_waitcnt lgkmcnt(0)\n  s_setprio 1\n");
                    let mut mf = mfma_half_ops(cur, 0);
                    mf.extend(mfma_half_ops(cur, 1));
                    let rds = dsr_stage_ops(pair + 1, nxt, 0);
                    interleave_ops(out, &mf, &rds);
                    out.push_str("  s_setprio 0\n");
                }
                let last_cur = (k_pairs - 1) & 1;
                let r0 = dsr_stage_ops(0, 0, 0);
                let g2 = if do_gld { gld_slot_ops(0) } else { Vec::new() };
                let mut comb = Vec::with_capacity(r0.len() + g2.len());
                for i in 0..r0.len().max(g2.len()) {
                    if i < r0.len() {
                        comb.push(r0[i].clone());
                    }
                    if i < g2.len() {
                        comb.push(g2[i].clone());
                    }
                }
                emit_dsw_and_mf1(out, last_cur, &comb);
            };

            let _ = writeln!(out, "{lpfx}_{tag}_loop:");
            emit_body_tail(out, true);
            let _ = write!(
                out,
                "  s_add_u32 s55, s55, {bk_bytes}\n\
                 \x20 s_sub_u32 s56, s56, 1\n\
                 \x20 s_cmp_gt_u32 s56, 0\n\
                 \x20 s_cbranch_scc1 {lpfx}_{tag}_loop\n"
            );

            let _ = writeln!(out, "{lpfx}_{tag}_penult:");
            emit_body_tail(out, false);
        }

        let _ = writeln!(out, "{lpfx}_{tag}_drain:");
        for pair in 0..k_pairs {
            let cur = pair & 1;
            let nxt = cur ^ 1;
            out.push_str("  s_waitcnt lgkmcnt(0)\n  s_setprio 1\n");
            let mut mf = mfma_half_ops(cur, 0);
            mf.extend(mfma_half_ops(cur, 1));
            if pair + 1 < k_pairs {
                let rds = dsr_stage_ops(pair + 1, nxt, 0);
                interleave_ops(out, &mf, &rds);
            } else {
                interleave_ops(out, &mf, &[]);
            }
            out.push_str("  s_setprio 0\n");
        }
        let _ = writeln!(out, "  s_branch {lpfx}_epi");
    };

    if dtype.is_fp8() {
        let _ = write!(
            out,
            "  s_bitcmp1_b32 s37, 8\n\
             \x20 s_cbranch_scc1 {lpfx}_go_fast\n"
        );
        emit_pipeline(out, "san", true);
        let _ = writeln!(out, "{lpfx}_go_fast:");
        emit_pipeline(out, "fast", false);
    } else {
        emit_pipeline(out, "main", false);
    }

    // ==================== EPILOGUE & SINGLE-PASS SPLIT-K REDUCTION ====================
    let _ = writeln!(out, "{lpfx}_epi:");
    let lane_mask = if is_32 { 31 } else { 15 };
    let lane_shift = if is_32 { 5 } else { 4 };
    out.push_str(&format!(
        "  v_lshrrev_b32_e32 v1, 6, v0\n\
         \x20 v_and_b32_e32 v2, 63, v0\n\
         \x20 v_and_b32_e32 v3, {lane_mask}, v2\n\
         \x20 v_lshrrev_b32_e32 v4, {lane_shift}, v2\n"
    ));

    // Each WG has `m_sub * n_sub * (acc_per_slot / 4)` 16B output chunks per lane (`32` for 256x256).
    let quads_per_slot = acc_per_slot / 4;
    let total_quads = m_sub * n_sub * quads_per_slot;
    let wave_elems = wtm * wtn;
    let tile_elems = bm * bn;
    let _ = write!(
        out,
        "  s_cmp_le_u32 s36, 1\n\
         \x20 s_cbranch_scc1 {lpfx}_epi_store\n\
         \x20 s_or_b64 s[72:73], s[84:85], s[84:85]\n\
         \x20 s_cbranch_scc0 {lpfx}_epi_store\n\
         \x20 s_barrier\n\
         \x20 s_mul_i32 s72, s2, s36\n\
         \x20 s_add_u32 s72, s72, s44\n\
         \x20 s_mov_b32 s73, {tile_elems}\n\
         \x20 v_mov_b32_e32 v14, s72\n\
         \x20 v_mov_b32_e32 v15, s73\n\
         \x20 v_mul_lo_u32 v16, v14, v15\n\
         \x20 v_mul_hi_u32 v17, v14, v15\n\
         \x20 s_mov_b32 s73, {wave_elems}\n\
         \x20 v_mul_lo_u32 v18, s73, v1\n\
         \x20 v_lshlrev_b32_e32 v19, 2, v2\n\
         \x20 v_add_u32_e32 v18, v18, v19\n\
         \x20 v_add_co_u32 v16, vcc, v16, v18\n\
         \x20 v_addc_co_u32 v17, vcc, 0, v17, vcc\n\
         \x20 v_lshrrev_b32_e32 v18, 30, v16\n\
         \x20 v_lshlrev_b32_e32 v17, 2, v17\n\
         \x20 v_or_b32_e32 v17, v17, v18\n\
         \x20 v_lshlrev_b32_e32 v16, 2, v16\n\
         \x20 v_add_co_u32 v26, vcc, s22, v16\n\
         \x20 v_mov_b32_e32 v19, s23\n\
         \x20 v_addc_co_u32 v27, vcc, v19, v17, vcc\n"
    );
    for q in (0..total_quads).step_by(4) {
        let batch = 4u32.min(total_quads - q);
        for j in 0..batch {
            let a0 = (q + j) * 4;
            let v0 = 32 + j * 4;
            for e in 0..4u32 {
                let _ = writeln!(out, "  v_accvgpr_read_b32 v{}, a{}", v0 + e, a0 + e);
            }
        }
        for j in 0..batch {
            let v0 = 32 + j * 4;
            let off = j * 1024;
            let _ = writeln!(
                out,
                "  global_store_dwordx4 v[26:27], v[{v0}:{}], off offset:{off} sc0 sc1",
                v0 + 3
            );
        }
        if q + batch < total_quads {
            out.push_str(
                "  v_add_co_u32 v26, vcc, 4096, v26\n\
                 \x20 v_addc_co_u32 v27, vcc, 0, v27, vcc\n",
            );
        }
    }
    let _ = write!(
        out,
        "  s_waitcnt vmcnt(0)\n\
         \x20 s_barrier\n\
         \x20 v_cmp_eq_u32_e64 s[50:51], 0, v0\n\
         \x20 s_and_saveexec_b64 s[80:81], s[50:51]\n\
         \x20 s_cbranch_execz {lpfx}_sk_not0\n\
         \x20 s_lshl_b32 s72, s2, 2\n\
         \x20 v_mov_b32_e32 v14, s72\n\
         \x20 v_mov_b32_e32 v15, 1\n\
         \x20 v_mov_b32_e32 v16, 0\n\
         \x20 global_atomic_add v17, v14, v15, s[84:85] sc0 sc1\n\
         \x20 s_waitcnt vmcnt(0)\n\
         \x20 ds_write_b32 v16, v17\n\
         \x20 s_waitcnt lgkmcnt(0)\n\
         \x20 v_add_u32_e32 v18, 1, v17\n\
         \x20 v_cmp_eq_u32_e32 vcc, s36, v18\n\
         \x20 s_and_b64 exec, vcc, exec\n\
         \x20 s_cbranch_execz {lpfx}_sk_not0\n\
         \x20 global_store_dword v14, v16, s[84:85] sc0 sc1\n\
         \x20 s_waitcnt vmcnt(0)\n\
         {lpfx}_sk_not0:\n\
         \x20 s_mov_b64 exec, s[48:49]\n\
         \x20 s_barrier\n\
         \x20 v_mov_b32_e32 v16, 0\n\
         \x20 ds_read_b32 v17, v16\n\
         \x20 s_waitcnt lgkmcnt(0)\n\
         \x20 v_readfirstlane_b32 s72, v17\n\
         \x20 s_add_u32 s72, s72, 1\n\
         \x20 s_cmp_lt_u32 s72, s36\n\
         \x20 s_cbranch_scc1 {lpfx}_exit\n"
    );

    let _ = write!(
        out,
        "  s_mul_i32 s72, s2, s36\n\
         \x20 s_mov_b32 s73, {tile_elems}\n\
         \x20 v_mov_b32_e32 v14, s72\n\
         \x20 v_mov_b32_e32 v15, s73\n\
         \x20 v_mul_lo_u32 v16, v14, v15\n\
         \x20 v_mul_hi_u32 v17, v14, v15\n\
         \x20 s_mov_b32 s73, {wave_elems}\n\
         \x20 v_mul_lo_u32 v18, s73, v1\n\
         \x20 v_lshlrev_b32_e32 v19, 2, v2\n\
         \x20 v_add_u32_e32 v18, v18, v19\n\
         \x20 v_add_co_u32 v16, vcc, v16, v18\n\
         \x20 v_addc_co_u32 v17, vcc, 0, v17, vcc\n\
         \x20 v_lshrrev_b32_e32 v18, 30, v16\n\
         \x20 v_lshlrev_b32_e32 v17, 2, v17\n\
         \x20 v_or_b32_e32 v17, v17, v18\n\
         \x20 v_lshlrev_b32_e32 v16, 2, v16\n\
         \x20 v_add_co_u32 v24, vcc, s22, v16\n\
         \x20 v_mov_b32_e32 v19, s23\n\
         \x20 v_addc_co_u32 v25, vcc, v19, v17, vcc\n\
         \x20 s_mov_b32 s74, {}\n",
        tile_elems * 4
    );
    for q in (0..total_quads).step_by(4) {
        let batch = 4u32.min(total_quads - q);
        for j in 0..batch {
            let a0 = (q + j) * 4;
            let v0 = 32 + j * 4;
            for e in 0..4u32 {
                let _ = writeln!(out, "  v_accvgpr_read_b32 v{}, a{}", v0 + e, a0 + e);
            }
        }
        let _ = write!(
            out,
            "  v_mov_b32_e32 v26, v24\n\
             \x20 v_mov_b32_e32 v27, v25\n\
             \x20 s_mov_b32 s75, 0\n\
             {lpfx}_red_s{q}:\n\
             \x20 s_cmp_eq_u32 s75, s44\n\
             \x20 s_cbranch_scc1 {lpfx}_red_skip{q}\n"
        );
        for j in 0..batch {
            let ld0 = 48 + j * 4;
            let off = j * 1024;
            let _ = writeln!(
                out,
                "  global_load_dwordx4 v[{ld0}:{}], v[26:27], off offset:{off} sc0 sc1",
                ld0 + 3
            );
        }
        out.push_str("  s_waitcnt vmcnt(0)\n");
        for j in 0..batch {
            let v0 = 32 + j * 4;
            let ld0 = 48 + j * 4;
            for e in 0..4u32 {
                let _ = writeln!(out, "  v_add_f32_e32 v{}, v{}, v{}", v0 + e, v0 + e, ld0 + e);
            }
        }
        let _ = write!(
            out,
            "{lpfx}_red_skip{q}:\n\
             \x20 v_add_co_u32 v26, vcc, s74, v26\n\
             \x20 v_addc_co_u32 v27, vcc, 0, v27, vcc\n\
             \x20 s_add_u32 s75, s75, 1\n\
             \x20 s_cmp_lt_u32 s75, s36\n\
             \x20 s_cbranch_scc1 {lpfx}_red_s{q}\n"
        );
        for j in 0..batch {
            let a0 = (q + j) * 4;
            let v0 = 32 + j * 4;
            for e in 0..4u32 {
                let _ = writeln!(out, "  v_accvgpr_write_b32 a{}, v{}", a0 + e, v0 + e);
            }
        }
        if q + batch < total_quads {
            out.push_str(
                "  v_add_co_u32 v24, vcc, 4096, v24\n\
                 \x20 v_addc_co_u32 v25, vcc, 0, v25, vcc\n",
            );
        }
    }
    out.push_str("  s_mov_b32 s36, 1\n");

    let _ = writeln!(out, "{lpfx}_epi_store:");
    let _ = write!(
        out,
        "  s_mov_b32 s70, s34\n\
         \x20 s_cmp_gt_u32 s36, 1\n\
         \x20 s_cbranch_scc1 {lpfx}_skip_scales\n\
         \x20 s_or_b64 s[72:73], s[24:25], s[24:25]\n\
         \x20 s_cbranch_scc0 {lpfx}_no_asc\n\
         \x20 s_load_dword s74, s[24:25], 0x0 glc\n\
         {lpfx}_no_asc:\n\
         \x20 s_or_b64 s[72:73], s[26:27], s[26:27]\n\
         \x20 s_cbranch_scc0 {lpfx}_no_bsc\n\
         \x20 s_load_dword s75, s[26:27], 0x0 glc\n\
         {lpfx}_no_bsc:\n\
         \x20 s_waitcnt lgkmcnt(0)\n\
         \x20 s_or_b64 s[72:73], s[24:25], s[24:25]\n\
         \x20 s_cbranch_scc0 {lpfx}_no_amul\n\
         \x20 v_mov_b32_e32 v14, s70\n\
         \x20 v_mov_b32_e32 v15, s74\n\
         \x20 v_mul_f32_e32 v14, v14, v15\n\
         \x20 s_nop 0\n\
         \x20 v_readfirstlane_b32 s70, v14\n\
         {lpfx}_no_amul:\n\
         \x20 s_or_b64 s[72:73], s[26:27], s[26:27]\n\
         \x20 s_cbranch_scc0 {lpfx}_skip_scales\n\
         \x20 v_mov_b32_e32 v14, s70\n\
         \x20 v_mov_b32_e32 v15, s75\n\
         \x20 v_mul_f32_e32 v14, v14, v15\n\
         \x20 s_nop 0\n\
         \x20 v_readfirstlane_b32 s70, v14\n\
         {lpfx}_skip_scales:\n\
         \x20 s_nop 15\n"
    );

    let _ = write!(
        out,
        "  v_and_b32_e32 v16, {wave_m_mask}, v1\n\
         \x20 v_lshrrev_b32_e32 v17, {wave_m_shift}, v1\n\
         \x20 s_mov_b32 s78, {wtm}\n\
         \x20 s_mov_b32 s79, {wtn}\n\
         \x20 v_mul_lo_u32 v16, s78, v16\n\
         \x20 v_mul_lo_u32 v17, s79, v17\n\
         \x20 v_add_u32_e32 v16, s45, v16\n\
         \x20 v_add_u32_e32 v17, s46, v17\n\
         \x20 v_lshlrev_b32_e32 v18, 2, v4\n\
         \x20 v_add_u32_e32 v16, v16, v18\n\
         \x20 v_add_u32_e32 v17, v17, v3\n"
    );

    let _ = write!(
        out,
        "  s_cmp_gt_u32 s36, 1\n\
         \x20 s_cbranch_scc1 {lpfx}_epi_splitk\n\
         \x20 s_cmp_eq_u32 s35, 0\n\
         \x20 s_cbranch_scc1 {lpfx}_epi_f16\n\
         \x20 s_cmp_eq_u32 s35, 2\n\
         \x20 s_cbranch_scc1 {lpfx}_epi_bf16\n\
         \x20 s_branch {lpfx}_epi_f32\n"
    );

    let emit_cvts = |out: &mut String, mode: &str| {
        if mode == "f16" {
            out.push_str(
                "  v_cvt_pkrtz_f16_f32 v36, v32, v33\n\
                 \x20 v_cvt_pkrtz_f16_f32 v37, v34, v35\n",
            );
        } else {
            out.push_str("  v_mov_b32_e32 v37, s58\n");
            for e in 0..4u32 {
                let vf = 32 + e;
                let _ = write!(
                    out,
                    "  v_cmp_u_f32_e64 s[82:83], v{vf}, v{vf}\n\
                     \x20 v_bfe_u32 v36, v{vf}, 16, 1\n\
                     \x20 v_add_u32_e32 v36, 0x7fff, v36\n\
                     \x20 v_add_u32_e32 v36, v{vf}, v36\n\
                     \x20 v_cndmask_b32_e64 v{vf}, v36, v37, s[82:83]\n"
                );
            }
            out.push_str(
                "  v_lshrrev_b32_e32 v36, 16, v32\n\
                 \x20 v_and_or_b32 v36, s52, v33, v36\n\
                 \x20 v_lshrrev_b32_e32 v37, 16, v34\n\
                 \x20 v_and_or_b32 v37, s52, v35, v37\n",
            );
        }
    };

    let mut emit_store_mode = |mode: &str| {
        let lbl = format!("{lpfx}_epi_{mode}");
        let _ = writeln!(out, "{lbl}:");
        let is_splitk = mode == "splitk";
        if mode == "f16" || mode == "bf16" {
            let edge_lbl = format!("{lbl}_edge");
            let _ = write!(
                out,
                "  s_add_u32 s72, s45, {bm}\n\
                 \x20 s_cmp_le_u32 s72, s28\n\
                 \x20 s_cbranch_scc0 {edge_lbl}\n\
                 \x20 s_add_u32 s72, s46, {bn}\n\
                 \x20 s_cmp_le_u32 s72, s29\n\
                 \x20 s_cbranch_scc0 {edge_lbl}\n\
                 \x20 s_barrier\n"
            );
            let col_stride = wtm * 2 + 8;
            let n_lds_cols = shape.mfma_mn();
            let wave_lds_bytes = n_lds_cols * col_stride;
            let (store_bytes, store_shift, lanes_per_col, lanes_shift, cols_per_pass, passes, elems_shift) =
                match (is_32, wtm) {
                    (true, 64) => (16u32, 4u32, 8u32, 3u32, 8u32, 4u32, 3u32),
                    (false, 64) => (16u32, 4u32, 8u32, 3u32, 8u32, 2u32, 3u32),
                    (false, 32) => (16u32, 4u32, 4u32, 2u32, 16u32, 1u32, 3u32),
                    _ => (8u32, 3u32, 4u32, 2u32, 16u32, 1u32, 2u32),
                };
            let _ = write!(
                out,
                "  s_mov_b32 s72, {wave_lds_bytes}\n\
                 \x20 s_mov_b32 s73, {col_stride}\n\
                 \x20 v_mul_lo_u32 v19, s72, v1\n\
                 \x20 v_mul_lo_u32 v21, s73, v3\n\
                 \x20 v_add_u32_e32 v19, v19, v21\n\
                 \x20 v_lshlrev_b32_e32 v21, 3, v4\n\
                 \x20 v_add_u32_e32 v19, v19, v21\n\
                 \x20 v_mul_lo_u32 v20, s72, v1\n\
                 \x20 v_lshrrev_b32_e32 v21, {lanes_shift}, v2\n\
                 \x20 v_mul_lo_u32 v22, s73, v21\n\
                 \x20 v_add_u32_e32 v20, v20, v22\n\
                 \x20 v_and_b32_e32 v22, {}, v2\n\
                 \x20 v_lshlrev_b32_e32 v23, {store_shift}, v22\n\
                 \x20 v_add_u32_e32 v20, v20, v23\n\
                 \x20 v_and_b32_e32 v26, {wave_m_mask}, v1\n\
                 \x20 s_mov_b32 s72, {wtm}\n\
                 \x20 v_mul_lo_u32 v26, s72, v26\n\
                 \x20 v_add_u32_e32 v26, s45, v26\n\
                 \x20 v_lshlrev_b32_e32 v23, {elems_shift}, v22\n\
                 \x20 v_add_u32_e32 v26, v26, v23\n\
                 \x20 v_lshrrev_b32_e32 v27, {wave_m_shift}, v1\n\
                 \x20 s_mov_b32 s72, {wtn}\n\
                 \x20 v_mul_lo_u32 v27, s72, v27\n\
                 \x20 v_add_u32_e32 v27, s46, v27\n\
                 \x20 v_add_u32_e32 v27, v27, v21\n\
                 \x20 v_mul_lo_u32 v24, v27, s33\n\
                 \x20 v_mov_b32_e32 v28, s33\n\
                 \x20 v_mul_hi_u32 v25, v27, v28\n\
                 \x20 v_add_co_u32 v24, vcc, v24, v26\n\
                 \x20 v_addc_co_u32 v25, vcc, 0, v25, vcc\n\
                 \x20 v_lshrrev_b32_e32 v29, 31, v24\n\
                 \x20 v_lshlrev_b32_e32 v25, 1, v25\n\
                 \x20 v_or_b32_e32 v25, v25, v29\n\
                 \x20 v_lshlrev_b32_e32 v24, 1, v24\n\
                 \x20 v_add_co_u32 v24, vcc, s20, v24\n\
                 \x20 v_mov_b32_e32 v28, s21\n\
                 \x20 v_addc_co_u32 v25, vcc, v28, v25, vcc\n\
                 \x20 v_mov_b32_e32 v28, {cols_per_pass}\n\
                 \x20 v_mov_b32_e32 v29, s33\n\
                 \x20 v_mul_lo_u32 v26, v28, v29\n\
                 \x20 v_mul_hi_u32 v27, v28, v29\n\
                 \x20 v_lshrrev_b32_e32 v28, 31, v26\n\
                 \x20 v_lshlrev_b32_e32 v27, 1, v27\n\
                 \x20 v_or_b32_e32 v27, v27, v28\n\
                 \x20 v_lshlrev_b32_e32 v26, 1, v26\n\
                 \x20 s_nop 0\n\
                 \x20 v_readfirstlane_b32 s72, v26\n\
                 \x20 v_readfirstlane_b32 s73, v27\n\
                 \x20 s_nop 1\n",
                lanes_per_col - 1,
            );
            for ni in 0..n_sub {
                for mi in 0..m_sub {
                    let slot = mi * n_sub + ni;
                    for blk in 0..quads_per_slot {
                        let a0 = slot * acc_per_slot + blk * 4;
                        for e in 0..4u32 {
                            let _ = writeln!(out, "  v_accvgpr_read_b32 v{}, a{}", 32 + e, a0 + e);
                        }
                        for e in 0..4u32 {
                            let _ = writeln!(out, "  v_mul_f32_e32 v{}, s70, v{}", 32 + e, 32 + e);
                        }
                        emit_cvts(out, mode);
                        let ds_off = (mi * shape.mfma_mn() + blk * 8) * 2;
                        let _ = writeln!(out, "  ds_write_b64 v19, v[36:37] offset:{ds_off}");
                    }
                }
                out.push_str("  s_waitcnt lgkmcnt(0)\n");
                for p in 0..passes {
                    let rd_off = p * cols_per_pass * col_stride;
                    if store_bytes == 16 {
                        let _ = write!(
                            out,
                            "  ds_read_b128 v[32:35], v20 offset:{rd_off}\n\
                             \x20 s_waitcnt lgkmcnt(0)\n\
                             \x20 global_store_dwordx4 v[24:25], v[32:35], off\n"
                        );
                    } else {
                        let _ = write!(
                            out,
                            "  ds_read_b64 v[32:33], v20 offset:{rd_off}\n\
                             \x20 s_waitcnt lgkmcnt(0)\n\
                             \x20 global_store_dwordx2 v[24:25], v[32:33], off\n"
                        );
                    }
                    if !(ni + 1 == n_sub && p + 1 == passes) {
                        out.push_str(
                            "  v_add_co_u32 v24, vcc, s72, v24\n\
                             \x20 v_mov_b32_e32 v26, s73\n\
                             \x20 v_addc_co_u32 v25, vcc, v26, v25, vcc\n",
                        );
                    }
                }
            }
            let _ = writeln!(out, "  s_branch {lpfx}_exit\n{edge_lbl}:");
        }
        if is_splitk {
            out.push_str(
                "  v_mov_b32_e32 v14, s28\n\
                 \x20 v_mov_b32_e32 v15, s29\n\
                 \x20 v_mul_lo_u32 v20, v14, v15\n\
                 \x20 v_mul_hi_u32 v21, v14, v15\n\
                 \x20 v_mov_b32_e32 v19, s44\n\
                 \x20 v_mul_lo_u32 v22, v20, v19\n\
                 \x20 v_mul_hi_u32 v23, v20, v19\n\
                 \x20 v_mul_lo_u32 v24, v21, v19\n\
                 \x20 v_add_u32_e32 v23, v23, v24\n\
                 \x20 v_lshrrev_b32_e32 v24, 30, v22\n\
                 \x20 v_lshlrev_b32_e32 v23, 2, v23\n\
                 \x20 v_or_b32_e32 v23, v23, v24\n\
                 \x20 v_lshlrev_b32_e32 v22, 2, v22\n\
                 \x20 v_add_co_u32 v22, vcc, s22, v22\n\
                 \x20 v_mov_b32_e32 v24, s23\n\
                 \x20 v_addc_co_u32 v23, vcc, v24, v23, vcc\n\
                 \x20 s_nop 0\n\
                 \x20 v_readfirstlane_b32 s76, v22\n\
                 \x20 v_readfirstlane_b32 s77, v23\n\
                 \x20 s_nop 3\n",
            );
        }
        let (base_lo, base_hi, ld_reg, elem_shift) = if is_splitk {
            ("s76", "s77", "s28", 2u32)
        } else if mode == "f32" {
            ("s20", "s21", "s33", 2u32)
        } else {
            ("s20", "s21", "s33", 1u32)
        };
        out.push_str(&format!("  v_mov_b32_e32 v28, {base_hi}\n"));

        for ni in 0..n_sub {
            let cn = ni * shape.mfma_mn();
            let _ = write!(
                out,
                "  v_add_u32_e32 v20, {cn}, v17\n\
                 \x20 v_cmp_lt_u32_e64 s[50:51], v20, s29\n\
                 \x20 v_mul_lo_u32 v22, v20, {ld_reg}\n\
                 \x20 v_mov_b32_e32 v23, {ld_reg}\n\
                 \x20 v_mul_hi_u32 v23, v20, v23\n"
            );
            for mi in 0..m_sub {
                let slot = mi * n_sub + ni;
                for blk in 0..quads_per_slot {
                    let rm = mi * shape.mfma_mn() + blk * 8;
                    let a0 = slot * acc_per_slot + blk * 4;
                    let _ = write!(
                        out,
                        "  v_add_u32_e32 v21, {rm}, v16\n\
                         \x20 v_cmp_lt_u32_e64 s[78:79], v21, s28\n\
                         \x20 s_and_b64 s[78:79], s[50:51], s[78:79]\n"
                    );
                    for e in 0..4u32 {
                        let _ = writeln!(out, "  v_accvgpr_read_b32 v{}, a{}", 32 + e, a0 + e);
                    }
                    if !is_splitk {
                        for e in 0..4u32 {
                            let _ = writeln!(out, "  v_mul_f32_e32 v{}, s70, v{}", 32 + e, 32 + e);
                        }
                    }
                    let _ = write!(
                        out,
                        "  v_add_co_u32 v24, vcc, v22, v21\n\
                         \x20 v_addc_co_u32 v25, vcc, 0, v23, vcc\n\
                         \x20 v_lshrrev_b32_e32 v29, {}, v24\n\
                         \x20 v_lshlrev_b32_e32 v25, {elem_shift}, v25\n\
                         \x20 v_or_b32_e32 v25, v25, v29\n\
                         \x20 v_lshlrev_b32_e32 v24, {elem_shift}, v24\n\
                         \x20 v_add_co_u32 v26, vcc, {base_lo}, v24\n\
                         \x20 v_addc_co_u32 v27, vcc, v28, v25, vcc\n",
                        32 - elem_shift
                    );
                    match mode {
                        "f16" | "bf16" => {
                            emit_cvts(out, mode);
                            out.push_str(
                                "  s_and_saveexec_b64 s[80:81], s[78:79]\n\
                                 \x20 global_store_dwordx2 v[26:27], v[36:37], off\n\
                                 \x20 s_mov_b64 exec, s[48:49]\n",
                            );
                        }
                        _ => {
                            out.push_str(
                                "  s_and_saveexec_b64 s[80:81], s[78:79]\n\
                                 \x20 global_store_dwordx4 v[26:27], v[32:35], off\n\
                                 \x20 s_mov_b64 exec, s[48:49]\n",
                            );
                        }
                    }
                }
            }
        }
        let _ = writeln!(out, "  s_branch {lpfx}_exit");
    };

    emit_store_mode("f16");
    emit_store_mode("bf16");
    emit_store_mode("f32");
    emit_store_mode("splitk");

    let _ = write!(
        out,
        "{lpfx}_exit:\n\
         \x20 s_endpgm\n\
         .Lfunc_end_{kid}:\n\
         \x20 .size {name}, .Lfunc_end_{kid}-{name}\n\n\
         .rodata\n\
         .p2align 6\n\
         .amdhsa_kernel {name}\n\
         \x20 .amdhsa_group_segment_fixed_size {}\n\
         \x20 .amdhsa_private_segment_fixed_size 0\n\
         \x20 .amdhsa_kernarg_size {AMDA_ASM_GEMM_KERNARG_BYTES}\n\
         \x20 .amdhsa_user_sgpr_count 2\n\
         \x20 .amdhsa_user_sgpr_kernarg_segment_ptr 1\n\
         \x20 .amdhsa_system_sgpr_workgroup_id_x 1\n\
         \x20 .amdhsa_system_sgpr_workgroup_id_y 1\n\
         \x20 .amdhsa_system_sgpr_workgroup_id_z 1\n\
         \x20 .amdhsa_system_vgpr_workitem_id 0\n\
         \x20 .amdhsa_next_free_vgpr {total_vregs}\n\
         \x20 .amdhsa_accum_offset {accum_off}\n\
         \x20 .amdhsa_next_free_sgpr 96\n\
         \x20 .amdhsa_reserve_vcc 1\n\
         \x20 .amdhsa_float_denorm_mode_32 3\n\
         \x20 .amdhsa_float_denorm_mode_16_64 3\n\
         \x20 .amdhsa_dx10_clamp 1\n\
         \x20 .amdhsa_ieee_mode 1\n\
         .end_amdhsa_kernel\n\n",
        shape.lds_bytes()
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llvm_toolchain::{
        compile_llvm_ir_and_asm_to_hsaco, disassemble_hsaco_with_objdump, LlvmToolchain,
    };
    use amda_elf::IsaTarget;

    #[test]
    fn cdna3_asm_gemm_module_assembles_and_disassembles_zero_spill() {
        let _env_lock = crate::llvm_toolchain::read_external_llvm_env_lock();
        let tc = LlvmToolchain::discover();
        if std::env::var("AMDA_DISABLE_EXTERNAL_LLVM").as_deref() == Ok("1")
            || !tc.has_codegen_tools()
            || !tc.has_asm_tools()
        {
            return;
        }
        let dummy_ir =
            "target triple = \"amdgcn-amd-amdhsa\"\ndefine amdgpu_kernel void @amda_asm_dummy() { ret void }\n";
        let asm = emit_cdna3_asm_gemm_module();
        let raw_hsaco = compile_llvm_ir_and_asm_to_hsaco(
            dummy_ir,
            &[("cdna3_asm_gemm", &asm)],
            IsaTarget::Gfx942,
        )
        .expect("cdna3_asm_gemm.s must assemble and link cleanly on gfx942");
        let mut metas = vec![KernelMetadata {
            name: "amda_asm_dummy".to_owned(),
            symbol: "amda_asm_dummy.kd".to_owned(),
            kernarg_segment_size: 0,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 256,
            args: Vec::new(),
        }];
        metas.extend(cdna3_asm_gemm_kernel_metadata_list());
        let hsaco = amda_elf::append_amda_sections_to_hsaco(&raw_hsaco, &metas, None)
            .expect("append .note.amda");
        let parsed = amda_elf::parse_hsaco(&hsaco).expect("parse HSACO");
        assert_eq!(parsed.isa, IsaTarget::Gfx942);
        assert_eq!(parsed.kernels.len(), 1 + CDNA3_ASM_GEMM_VARIANTS.len());
        for kd in &parsed.kernel_descriptors {
            assert_eq!(
                kd.private_segment_fixed_size, 0,
                "CDNA3 .s kernel descriptor spilled to scratch!"
            );
        }
        let dis = disassemble_hsaco_with_objdump(&hsaco, IsaTarget::Gfx942)
            .expect("llvm-objdump")
            .expect("disassembly text");
        assert!(dis.contains("v_mfma_f32_32x32x8_f16"), "missing 32x32 f16");
        assert!(
            dis.contains("v_mfma_f32_32x32x8_bf16") || dis.contains("v_mfma_f32_32x32x8bf16"),
            "missing 32x32 bf16"
        );
        assert!(dis.contains("v_mfma_f32_32x32x16_fp8_fp8"), "missing 32x32 fp8");
        assert!(dis.contains("v_mfma_f32_16x16x16_f16"), "missing 16x16 f16");
        assert!(dis.contains("buffer_load_dwordx4"), "missing buffer_load_dwordx4");
        assert!(dis.contains("ds_write_b128"), "missing ds_write_b128");
        assert!(dis.contains("ds_read_b128"), "missing ds_read_b128");
        assert!(dis.contains("s_setprio 1"), "missing s_setprio 1");
        assert!(dis.contains("global_atomic_add"), "missing single-pass split-k atomic");
    }
}
