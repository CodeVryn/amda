//! Phase 1 CDNA4 (`gfx950` / MI355X) AMDGPU Assembly (`.s`) GEMM Microkernels.
//!
//! Unified 8-wave (`512` threads, `4x2` wave grid) `SIA4` microkernels across the 6 canonical tile
//! shapes, mirroring the exact 120-byte kernarg ABI ([`amda_asm_gemm_kernel_args`]) and symbol
//! naming (`amda_asm_gemm_{shape}_{dtype}`) of [`crate::cdna3_asm_gemm`], tuned for CDNA4:
//! * Direct global→LDS DMA (`buffer_load_dwordx4 ... offen lds` with pre-swizzled global column
//!   offsets and per-wave `m0` base) — removes the 32-VGPR staging buffer and all `ds_write_b128`s.
//! * Double-buffered LDS (`128 KiB <= 160 KiB/CU` for `256x256`/`256x224`, `96 KiB` for `256x128`,
//!   `64 KiB` for `128x128`/`64x64`; single-buffered `48 KiB` on `128x64` to preserve 3 WGs/CU) with
//!   a **single `s_barrier` per K-iteration**.
//! * Double-buffered operand VGPRs (`op_slots = 2`) for all FP16/BF16 kernels **and** `256x256`
//!   OCP FP8 (`248 <= 256` VGPRs), removing `s_nop 15` and cold `lgkmcnt(0)` stalls.
//! * IEEE round-to-nearest-even FP16 epilogue conversion (`v_cvt_pk_f16_f32`).
//! * OCP FP8 (`cbsz`/`blgp`, **NO** SWAR `-0.0` sanitizer, **NO** `alpha * 4.0`).

use crate::cdna3_asm_gemm::{
    amda_asm_gemm_kernel_args, AsmGemmDtype, AsmGemmShape, AMDA_ASM_GEMM_KERNARG_BYTES,
    CDNA3_ASM_GEMM_VARIANTS,
};
use amda_elf::KernelMetadata;
use std::fmt::Write as _;

/// Canonical `(shape, dtype)` variants emitted for `gfx950` (24 kernels).
pub const CDNA4_ASM_GEMM_VARIANTS: [(AsmGemmShape, AsmGemmDtype); 24] = CDNA3_ASM_GEMM_VARIANTS;

/// Whether `shape` uses double-buffered LDS on CDNA4 (`160 KiB/CU`).
///
/// `Tile128x64` stays single-buffered (`48 KiB`) so 3 WGs/CU (`144 KiB <= 160 KiB`) can reside.
pub const fn cdna4_is_double_buffered(shape: AsmGemmShape) -> bool {
    !matches!(shape, AsmGemmShape::Tile128x64)
}

/// Total LDS bytes reserved per workgroup for `shape` on CDNA4 (`gfx950`).
pub const fn cdna4_lds_bytes(shape: AsmGemmShape) -> u32 {
    let stages = if cdna4_is_double_buffered(shape) { 2 } else { 1 };
    shape.lds_stage_bytes() * stages
}

/// Returns the canonical symbol name for `(shape, dtype)`.
pub fn cdna4_asm_gemm_kernel_name(shape: AsmGemmShape, dtype: AsmGemmDtype) -> String {
    format!("amda_asm_gemm_{}_{}", shape.tag(), dtype.suffix())
}

/// Returns [`KernelMetadata`] entries for all `gfx950` `.s` GEMM microkernels.
pub fn cdna4_asm_gemm_kernel_metadata_list() -> Vec<KernelMetadata> {
    let args = amda_asm_gemm_kernel_args();
    CDNA4_ASM_GEMM_VARIANTS
        .iter()
        .map(|&(shape, dtype)| {
            let name = cdna4_asm_gemm_kernel_name(shape, dtype);
            KernelMetadata {
                symbol: format!("{name}.kd"),
                name,
                kernarg_segment_size: AMDA_ASM_GEMM_KERNARG_BYTES,
                group_segment_fixed_size: cdna4_lds_bytes(shape),
                private_segment_fixed_size: 0,
                wavefront_size: 64,
                max_flat_workgroup_size: shape.threads(),
                args: args.clone(),
            }
        })
        .collect()
}

/// Emits complete `gfx950` AMDGPU assembly for all [`CDNA4_ASM_GEMM_VARIANTS`].
pub fn emit_cdna4_asm_gemm_module() -> String {
    let mut out = String::with_capacity(640 * 1024);
    out.push_str(".amdgcn_target \"amdgcn-amd-amdhsa--gfx950\"\n");
    for (idx, &(shape, dtype)) in CDNA4_ASM_GEMM_VARIANTS.iter().enumerate() {
        emit_single_kernel(&mut out, idx, shape, dtype);
    }
    // Emit standard CDNA `s_nop 0` (`0xbf800000`) trailing prefetch cushion after `.text`.
    out.push_str("  .text\n  .p2alignl 6, 0xbf800000\n  .fill 256, 4, 0xbf800000\n");
    out
}

fn mfma_mnemonic(is_32: bool, dtype: AsmGemmDtype) -> &'static str {
    match (is_32, dtype) {
        (true, AsmGemmDtype::F16) => "v_mfma_f32_32x32x16_f16",
        (true, AsmGemmDtype::Bf16) => "v_mfma_f32_32x32x16_bf16",
        (false, AsmGemmDtype::F16) => "v_mfma_f32_16x16x32_f16",
        (false, AsmGemmDtype::Bf16) => "v_mfma_f32_16x16x32_bf16",
        (true, _) => "v_mfma_f32_32x32x64_f8f6f4",
        (false, _) => "v_mfma_f32_16x16x128_f8f6f4",
    }
}

/// Returns `(cbsz, blgp)` encoding for OCP FP8 (`0` = E4M3, `1` = E5M2).
const fn fp8_format_mods(dtype: AsmGemmDtype) -> (u32, u32) {
    match dtype {
        AsmGemmDtype::E4m3E4m3 => (0, 0),
        AsmGemmDtype::E4m3E5m2 => (0, 1),
        AsmGemmDtype::E5m2E4m3 => (1, 0),
        AsmGemmDtype::E5m2E5m2 => (1, 1),
        AsmGemmDtype::F16 | AsmGemmDtype::Bf16 => (0, 0),
    }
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

fn emit_single_kernel(out: &mut String, kid: usize, shape: AsmGemmShape, dtype: AsmGemmDtype) {
    let name = cdna4_asm_gemm_kernel_name(shape, dtype);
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
    let is_32 = shape.is_32x32();
    let is_fp8 = dtype.is_fp8();
    let mfma_mn = if is_32 { 32u32 } else { 16u32 };
    let wtm = bm / 4;
    let wtn = bn / 2;
    let m_sub = wtm / mfma_mn;
    let n_sub = wtn / mfma_mn;
    let acc_per_slot = if is_32 { 16u32 } else { 4u32 };
    let acc_regs = m_sub * n_sub * acc_per_slot;
    let wave_m_mask = 3u32;
    let wave_m_shift = 2u32;
    let sb_off = bm * bk_bytes;

    // CDNA4 double-rate MFMA operand widths and K-pairs per BK tile:
    // - FP16/BF16: 4 VGPRs (1 x ds_read_b128 = 8 elems/lane)
    //   - 16x16x32: K=32 elems = 64 B across lg=0..3 -> bk_bytes / 64 pairs
    //   - 32x32x16: K=16 elems = 32 B across lg=0..1 -> bk_bytes / 32 pairs
    // - OCP FP8 (f8f6f4): 8 VGPRs (2 x ds_read_b128 = 32 elems/lane)
    //   - 16x16x128: K=128 elems = 128 B across lg=0..3 -> bk_bytes / 128 pairs
    //   - 32x32x64:  K=64  elems = 64 B  across lg=0..1 -> bk_bytes / 64 pairs
    let op_regs = if is_fp8 { 8u32 } else { 4u32 };
    let dsr_per_op = if is_fp8 { 2u32 } else { 1u32 };
    let k_pairs = match (is_fp8, is_32) {
        (false, true) => bk_bytes / 32,
        (false, false) => bk_bytes / 64,
        (true, true) => bk_bytes / 64,
        (true, false) => bk_bytes / 128,
    };
    let is_db = cdna4_is_double_buffered(shape);
    let lds_stage_bytes = shape.lds_stage_bytes();
    // Double-buffer operands for all FP16/BF16 tiles AND for Tile256x256 FP8 (direct global->LDS
    // drops the 32-VGPR staging buffer so 24 + 96 = 120, total_vregs = 248 <= 256).
    // Tile256x224 FP8 stays single-buffered (2x88+16+112=304 > 256); Tile128x128 FP8 stays
    // single-buffered (96 <= 128 VGPRs) to keep 2 WGs/CU occupancy.
    let op_slots = if !is_fp8 || is_32 { 2u32 } else { 1u32 };

    assert!(a_chunks <= 4 && b_chunks <= 4 && (1..=4).contains(&k_pairs));
    let gld_a_voff_base = 2u32;
    let gld_b_voff_base = gld_a_voff_base + a_chunks;
    let rd_lds_a_base = gld_b_voff_base + b_chunks;
    let rd_lds_b_base = rd_lds_a_base + k_pairs * dsr_per_op;
    let coords_end = rd_lds_b_base + k_pairs * dsr_per_op;

    // Align operand buffers to 8 VGPRs so both 4- and 8-VGPR tuples are aligned.
    // Direct global->LDS DMA (`buffer_load_dwordx4 ... offen lds`) eliminates `gld_slot_regs`.
    let gld0_base = coords_end.next_multiple_of(8);
    let op_base = gld0_base;
    assert!(op_base.is_multiple_of(4));
    if is_fp8 {
        assert!(op_base.is_multiple_of(8));
    }
    let pair_a_regs = m_sub * op_regs;
    let pair_b_regs = n_sub * op_regs;
    let pair_stride = pair_a_regs + pair_b_regs;
    let accum_off = (op_base + op_slots * pair_stride)
        .next_multiple_of(4)
        .max(64);
    let total_vregs = accum_off + acc_regs;
    assert!(
        accum_off.is_multiple_of(4) && accum_off >= 64 && total_vregs <= 256,
        "{name}: accum_off={accum_off} acc_regs={acc_regs} total_vregs={total_vregs}"
    );
    let _ = total_gld;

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
    // XCD remap on multi-wave/cube grids (`n_tiles >= 64`) keeps adjacent tiles on the same XCD.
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
         \x20 s_mov_b32 s58, 0x7fc00000\n",
    );

    // Pre-swizzle the global column offset so linear per-lane `buffer_load_dwordx4 ... offen lds`
    // writes into LDS already bank-conflict-free (`LDS[r, c] = global[r, c ^ (r & 7)]`).
    // Because XOR is self-inverse, the `ds_read_b128` XOR coordinate reads back exact logical order.
    let t0 = gld0_base;
    let t1 = gld0_base + 1;
    let t2 = gld0_base + 2;
    let t3 = gld0_base + 3;
    let chunk_mask = chunks_per_row - 1;
    let _ = write!(
        out,
        "  v_lshrrev_b32_e32 v{t0}, 6, v0\n\
         \x20 s_nop 0\n\
         \x20 v_readfirstlane_b32 s80, v{t0}\n\
         \x20 s_lshl_b32 s80, s80, 10\n\
         \x20 s_mov_b32 s86, {lds_stage_bytes}\n\
         \x20 s_add_u32 s81, s80, s86\n\
         \x20 v_lshrrev_b32_e32 v{t0}, {chunks_shift}, v0\n\
         \x20 v_and_b32_e32 v{t1}, {chunk_mask}, v0\n\
         \x20 v_and_b32_e32 v{t2}, 7, v{t0}\n\
         \x20 v_xor_b32_e32 v{t1}, v{t1}, v{t2}\n\
         \x20 v_lshlrev_b32_e32 v{t1}, 4, v{t1}\n"
    );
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

    // LDS read coordinates:
    // - FP16/BF16: 1 x ds_read_b128 (8 consecutive elems/lane)
    //   - 16x16x32: chunk = (pair * 4 + lg) ^ (l16 & 7)
    //   - 32x32x16: chunk = (pair * 2 + lg) ^ (l32 & 7)
    // - OCP FP8 (f8f6f4): 2 x ds_read_b128 (32 consecutive elems/lane)
    //   - 16x16x128: chunk = (pair * 8 + 2 * lg + h) ^ (l16 & 7)
    //   - 32x32x64:  chunk = (pair * 4 + 2 * lg + h) ^ (l32 & 7)
    let t4 = gld0_base + 4;
    let t5 = gld0_base + 5;
    let t6 = gld0_base + 6;
    let lane_mask = if is_32 { 31 } else { 15 };
    let lane_shift = if is_32 { 5 } else { 4 };
    let pair_mul = match (is_fp8, is_32) {
        (false, true) => 2u32,
        (false, false) => 4u32,
        (true, true) => 4u32,
        (true, false) => 8u32,
    };
    let _ = write!(
        out,
        "  v_lshrrev_b32_e32 v{t4}, 6, v0\n\
         \x20 v_and_b32_e32 v{t5}, 63, v0\n\
         \x20 v_and_b32_e32 v{t6}, {lane_mask}, v{t5}\n\
         \x20 v_lshrrev_b32_e32 v{t5}, {lane_shift}, v{t5}\n"
    );
    if is_fp8 {
        let _ = writeln!(out, "  v_lshlrev_b32_e32 v{t5}, 1, v{t5}");
    }
    let _ = write!(
        out,
        "  v_and_b32_e32 v{t0}, {wave_m_mask}, v{t4}\n\
         \x20 v_lshrrev_b32_e32 v{t1}, {wave_m_shift}, v{t4}\n\
         \x20 s_mov_b32 s78, {wtm}\n\
         \x20 s_mov_b32 s79, {wtn}\n\
         \x20 v_mul_lo_u32 v{t0}, s78, v{t0}\n\
         \x20 v_mul_lo_u32 v{t1}, s79, v{t1}\n\
         \x20 v_add_u32_e32 v{t0}, v{t0}, v{t6}\n\
         \x20 v_add_u32_e32 v{t1}, v{t1}, v{t6}\n\
         \x20 v_lshlrev_b32_e32 v{t0}, {bk_shift}, v{t0}\n\
         \x20 v_lshlrev_b32_e32 v{t1}, {bk_shift}, v{t1}\n\
         \x20 v_and_b32_e32 v{t2}, 7, v{t6}\n"
    );
    for pair in 0..k_pairs {
        for h in 0..dsr_per_op {
            let p_off = pair * pair_mul + h;
            let idx = pair * dsr_per_op + h;
            let _ = write!(
                out,
                "  v_add_u32_e32 v{t3}, {p_off}, v{t5}\n\
                 \x20 v_xor_b32_e32 v{t3}, v{t3}, v{t2}\n\
                 \x20 v_lshlrev_b32_e32 v{t3}, 4, v{t3}\n\
                 \x20 v_add_u32_e32 v{}, v{t0}, v{t3}\n\
                 \x20 v_add_u32_e32 v{}, v{t1}, v{t3}\n",
                rd_lds_a_base + idx,
                rd_lds_b_base + idx
            );
        }
    }

    // Each `buffer_load_dwordx4 ... offen lds` writes 512 * 16 = 8192 B across the 8 waves
    // (`1024 B` per wave starting at `m0`). Bundling `s_mov/s_add m0` + `s_nop 0` with the load
    // inside one `String` ensures `interleave_ops` never separates `m0` setup from its load.
    let gld_lds_ops = |buf: u32| -> Vec<String> {
        let buf_m0 = if buf == 0 { "s80" } else { "s81" };
        let mut ops = Vec::with_capacity((a_chunks + b_chunks) as usize);
        for c in 0..a_chunks {
            let voff = gld_a_voff_base + c;
            let m0_setup = if c == 0 {
                format!("  s_mov_b32 m0, {buf_m0}\n")
            } else {
                format!("  s_add_u32 m0, {buf_m0}, {}\n", c * 8192)
            };
            ops.push(format!(
                "{m0_setup}  s_nop 0\n  buffer_load_dwordx4 v{voff}, s[60:63], s55 offen lds\n"
            ));
        }
        for c in 0..b_chunks {
            let voff = gld_b_voff_base + c;
            let lds_off = sb_off + c * 8192;
            ops.push(format!(
                "  s_add_u32 m0, {buf_m0}, {lds_off}\n  s_nop 0\n  buffer_load_dwordx4 v{voff}, s[64:67], s55 offen lds\n"
            ));
        }
        ops
    };

    // Toggle `rd_lds_a`/`rd_lds_b` between stage 0 (`+0`) and stage 1 (`+lds_stage_bytes`).
    // Works for both power-of-two (65536, 32768) and non-power-of-two (49152) stage sizes while
    // keeping every `ds_read_b128` immediate `offset:` strictly within 16 bits (`<= 45056`).
    let emit_flip_rd_stage = |out: &mut String, to_stage: u32| {
        if !is_db {
            return;
        }
        let n_coords = k_pairs * dsr_per_op;
        if to_stage == 1 {
            for idx in 0..n_coords {
                let _ = writeln!(out, "  v_add_u32_e32 v{}, s86, v{}", rd_lds_a_base + idx, rd_lds_a_base + idx);
            }
            for idx in 0..n_coords {
                let _ = writeln!(out, "  v_add_u32_e32 v{}, s86, v{}", rd_lds_b_base + idx, rd_lds_b_base + idx);
            }
        } else {
            for idx in 0..n_coords {
                let _ = writeln!(out, "  v_subrev_u32_e32 v{}, s86, v{}", rd_lds_a_base + idx, rd_lds_a_base + idx);
            }
            for idx in 0..n_coords {
                let _ = writeln!(out, "  v_subrev_u32_e32 v{}, s86, v{}", rd_lds_b_base + idx, rd_lds_b_base + idx);
            }
        }
    };

    let dsr_stage_ops = |pair: u32, reg_slot: u32| -> Vec<String> {
        let p_reg = op_base + reg_slot * pair_stride;
        let sub_stride = mfma_mn * bk_bytes;
        let mut ops = Vec::with_capacity(((m_sub + n_sub) * dsr_per_op) as usize);
        for mi in 0..m_sub {
            let off = mi * sub_stride;
            for h in 0..dsr_per_op {
                let vdst = p_reg + mi * op_regs + h * 4;
                ops.push(format!(
                    "  ds_read_b128 v[{vdst}:{}], v{} offset:{off}\n",
                    vdst + 3,
                    rd_lds_a_base + pair * dsr_per_op + h
                ));
            }
        }
        for ni in 0..n_sub {
            let off = sb_off + ni * sub_stride;
            for h in 0..dsr_per_op {
                let vdst = p_reg + pair_a_regs + ni * op_regs + h * 4;
                ops.push(format!(
                    "  ds_read_b128 v[{vdst}:{}], v{} offset:{off}\n",
                    vdst + 3,
                    rd_lds_b_base + pair * dsr_per_op + h
                ));
            }
        }
        ops
    };

    let mfma_mnem = mfma_mnemonic(is_32, dtype);
    let (cbsz, blgp) = fp8_format_mods(dtype);
    let mfma_ops = |reg_slot: u32| -> Vec<String> {
        let p_reg = op_base + reg_slot * pair_stride;
        let mut ops = Vec::with_capacity((m_sub * n_sub) as usize);
        for mi in 0..m_sub {
            let va = p_reg + mi * op_regs;
            for ni in 0..n_sub {
                let vb = p_reg + pair_a_regs + ni * op_regs;
                let slot = mi * n_sub + ni;
                let acc_lo = slot * acc_per_slot;
                let acc_hi = acc_lo + acc_per_slot - 1;
                if is_fp8 {
                    ops.push(format!(
                        "  {mfma_mnem} a[{acc_lo}:{acc_hi}], v[{va}:{}], v[{vb}:{}], a[{acc_lo}:{acc_hi}] cbsz:{cbsz} blgp:{blgp}\n",
                        va + op_regs - 1,
                        vb + op_regs - 1,
                    ));
                } else {
                    ops.push(format!(
                        "  {mfma_mnem} a[{acc_lo}:{acc_hi}], v[{va}:{}], v[{vb}:{}], a[{acc_lo}:{acc_hi}]\n",
                        va + op_regs - 1,
                        vb + op_regs - 1,
                    ));
                }
            }
        }
        ops
    };

    // ==================== CDNA4 DIRECT-TO-LDS `SIA4` K-LOOP PIPELINE ====================
    // Prologue: load tile 0 directly into LDS buf 0, wait, barrier, issue pair 0 `ds_read`.
    for op in gld_lds_ops(0) {
        out.push_str(&op);
    }
    let _ = writeln!(out, "  s_add_u32 s55, s55, {bk_bytes}");
    out.push_str("  s_waitcnt vmcnt(0)\n  s_barrier\n");
    for op in dsr_stage_ops(0, 0) {
        out.push_str(&op);
    }
    if is_db {
        // Handle single-tile K (T == 1) without issuing an OOB prefetch into buf 1.
        let _ = write!(
            out,
            "  s_cmp_eq_u32 s56, 1\n\
             \x20 s_cbranch_scc1 {lpfx}_drain_0\n"
        );
        // Prefetch tile 1 directly into LDS buf 1 while tile 0 computes.
        for op in gld_lds_ops(1) {
            out.push_str(&op);
        }
        let _ = write!(
            out,
            "  s_add_u32 s55, s55, {bk_bytes}\n\
             \x20 s_sub_u32 s56, s56, 1\n"
        );

        let emit_db_stage = |out: &mut String, cur_buf: u32, do_gld: bool| {
            let nxt_buf = cur_buf ^ 1;
            if op_slots == 2 {
                for pair in 0..(k_pairs - 1) {
                    let cur_slot = pair & 1;
                    let nxt_slot = cur_slot ^ 1;
                    out.push_str("  s_waitcnt lgkmcnt(0)\n  s_setprio 1\n");
                    let mf = mfma_ops(cur_slot);
                    let rds = dsr_stage_ops(pair + 1, nxt_slot);
                    interleave_ops(out, &mf, &rds);
                    out.push_str("  s_setprio 0\n");
                }
                let last_slot = (k_pairs - 1) & 1;
                // Wait for this wave's final `ds_read` of `cur_buf` AND `nxt_buf` DMA,
                // then execute a single `s_barrier` covering both edges at once.
                out.push_str("  s_waitcnt lgkmcnt(0)\n  s_waitcnt vmcnt(0)\n  s_barrier\n");
                emit_flip_rd_stage(out, nxt_buf);
                out.push_str("  s_setprio 1\n");
                let mf = mfma_ops(last_slot);
                let r0 = dsr_stage_ops(0, 0);
                let g2 = if do_gld { gld_lds_ops(cur_buf) } else { Vec::new() };
                let mut comb = Vec::with_capacity(r0.len() + g2.len());
                for i in 0..r0.len().max(g2.len()) {
                    if i < g2.len() {
                        comb.push(g2[i].clone());
                    }
                    if i < r0.len() {
                        comb.push(r0[i].clone());
                    }
                }
                interleave_ops(out, &mf, &comb);
                out.push_str("  s_setprio 0\n");
            } else {
                // Single-buffered operand FP8 tiles (`Tile256x224`, `Tile128x128`, `k_pairs == 1`).
                assert_eq!(k_pairs, 1);
                out.push_str("  s_waitcnt lgkmcnt(0)\n  s_setprio 1\n");
                for m in &mfma_ops(0) {
                    out.push_str(m);
                }
                out.push_str("  s_setprio 0\n  s_waitcnt vmcnt(0)\n  s_barrier\n");
                emit_flip_rd_stage(out, nxt_buf);
                out.push_str("  s_nop 4\n");
                if do_gld {
                    for op in gld_lds_ops(cur_buf) {
                        out.push_str(&op);
                    }
                }
                for op in dsr_stage_ops(0, 0) {
                    out.push_str(&op);
                }
            }
            if do_gld {
                let _ = write!(
                    out,
                    "  s_add_u32 s55, s55, {bk_bytes}\n\
                     \x20 s_sub_u32 s56, s56, 1\n"
                );
            }
        };

        let emit_drain = |out: &mut String, label: &str| {
            let _ = writeln!(out, "{label}:");
            if op_slots == 2 {
                for pair in 0..k_pairs {
                    let cur_slot = pair & 1;
                    let nxt_slot = cur_slot ^ 1;
                    out.push_str("  s_waitcnt lgkmcnt(0)\n  s_setprio 1\n");
                    let mf = mfma_ops(cur_slot);
                    if pair + 1 < k_pairs {
                        let rds = dsr_stage_ops(pair + 1, nxt_slot);
                        interleave_ops(out, &mf, &rds);
                    } else {
                        interleave_ops(out, &mf, &[]);
                    }
                    out.push_str("  s_setprio 0\n");
                }
            } else {
                assert_eq!(k_pairs, 1);
                out.push_str("  s_waitcnt lgkmcnt(0)\n  s_setprio 1\n");
                for m in &mfma_ops(0) {
                    out.push_str(m);
                }
                out.push_str("  s_setprio 0\n");
            }
            let _ = writeln!(out, "  s_branch {lpfx}_epi");
        };

        let _ = write!(
            out,
            "{lpfx}_loop_s0:\n\
             \x20 s_cmp_eq_u32 s56, 1\n\
             \x20 s_cbranch_scc1 {lpfx}_last_s0\n"
        );
        emit_db_stage(out, 0, true);
        let _ = write!(
            out,
            "  s_cmp_eq_u32 s56, 1\n\
             \x20 s_cbranch_scc1 {lpfx}_last_s1\n"
        );
        emit_db_stage(out, 1, true);
        let _ = writeln!(out, "  s_branch {lpfx}_loop_s0");

        let _ = writeln!(out, "{lpfx}_last_s0:");
        emit_db_stage(out, 0, false);
        let _ = writeln!(out, "  s_branch {lpfx}_drain_1");

        let _ = writeln!(out, "{lpfx}_last_s1:");
        emit_db_stage(out, 1, false);
        emit_drain(out, &format!("{lpfx}_drain_0"));
        emit_drain(out, &format!("{lpfx}_drain_1"));
    } else {
        // Single-buffered direct-LDS (`Tile128x64`, `48 KiB` so 3 WGs/CU fit in 160 KiB).
        assert_eq!(op_slots, 2);
        let _ = write!(
            out,
            "  s_cmp_eq_u32 s56, 1\n\
             \x20 s_cbranch_scc1 {lpfx}_drain\n\
             {lpfx}_loop:\n"
        );
        for pair in 0..(k_pairs - 1) {
            let cur_slot = pair & 1;
            let nxt_slot = cur_slot ^ 1;
            out.push_str("  s_waitcnt lgkmcnt(0)\n  s_setprio 1\n");
            let mf = mfma_ops(cur_slot);
            let rds = dsr_stage_ops(pair + 1, nxt_slot);
            interleave_ops(out, &mf, &rds);
            out.push_str("  s_setprio 0\n");
        }
        let last_slot = (k_pairs - 1) & 1;
        out.push_str("  s_waitcnt lgkmcnt(0)\n  s_barrier\n  s_setprio 1\n");
        let mf_last = mfma_ops(last_slot);
        let g_next = gld_lds_ops(0);
        interleave_ops(out, &mf_last, &g_next);
        out.push_str("  s_setprio 0\n");
        let _ = write!(
            out,
            "  s_add_u32 s55, s55, {bk_bytes}\n\
             \x20 s_waitcnt vmcnt(0)\n\
             \x20 s_barrier\n"
        );
        for op in dsr_stage_ops(0, 0) {
            out.push_str(&op);
        }
        let _ = write!(
            out,
            "  s_sub_u32 s56, s56, 1\n\
             \x20 s_cmp_gt_u32 s56, 1\n\
             \x20 s_cbranch_scc1 {lpfx}_loop\n\
             {lpfx}_drain:\n"
        );
        for pair in 0..k_pairs {
            let cur_slot = pair & 1;
            let nxt_slot = cur_slot ^ 1;
            out.push_str("  s_waitcnt lgkmcnt(0)\n  s_setprio 1\n");
            let mf = mfma_ops(cur_slot);
            if pair + 1 < k_pairs {
                let rds = dsr_stage_ops(pair + 1, nxt_slot);
                interleave_ops(out, &mf, &rds);
            } else {
                interleave_ops(out, &mf, &[]);
            }
            out.push_str("  s_setprio 0\n");
        }
        let _ = writeln!(out, "  s_branch {lpfx}_epi");
    }

    // ==================== EPILOGUE & SINGLE-PASS SPLIT-K REDUCTION ====================
    let _ = writeln!(out, "{lpfx}_epi:");
    out.push_str(&format!(
        "  v_lshrrev_b32_e32 v1, 6, v0\n\
         \x20 v_and_b32_e32 v2, 63, v0\n\
         \x20 v_and_b32_e32 v3, {lane_mask}, v2\n\
         \x20 v_lshrrev_b32_e32 v4, {lane_shift}, v2\n"
    ));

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
                "  v_cvt_pk_f16_f32 v36, v32, v33\n\
                 \x20 v_cvt_pk_f16_f32 v37, v34, v35\n",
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
            let n_lds_cols = mfma_mn;
            let wave_lds_bytes = n_lds_cols * col_stride;
            let (
                store_bytes,
                store_shift,
                lanes_per_col,
                lanes_shift,
                cols_per_pass,
                passes,
                elems_shift,
            ) = match (is_32, wtm) {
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
                        let ds_off = (mi * mfma_mn + blk * 8) * 2;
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
            let cn = ni * mfma_mn;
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
                    let rm = mi * mfma_mn + blk * 8;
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
        cdna4_lds_bytes(shape)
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
    fn cdna4_asm_gemm_emits_expected_mfma_and_no_swar() {
        let asm = emit_cdna4_asm_gemm_module();
        assert!(asm.contains(".amdgcn_target \"amdgcn-amd-amdhsa--gfx950\""));
        assert!(asm.contains("v_mfma_f32_32x32x16_f16"));
        assert!(asm.contains("v_mfma_f32_32x32x16_bf16"));
        assert!(asm.contains("v_mfma_f32_16x16x32_f16"));
        assert!(asm.contains("v_mfma_f32_16x16x32_bf16"));
        assert!(asm.contains("v_mfma_f32_32x32x64_f8f6f4"));
        assert!(asm.contains("v_mfma_f32_16x16x128_f8f6f4"));
        assert!(asm.contains("buffer_load_dwordx4"));
        assert!(asm.contains("offen lds"));
        assert!(!asm.contains("ds_write_b128"), "CDNA4 SIA4 must DMA directly to LDS");
        assert!(asm.contains("v_cvt_pk_f16_f32"), "CDNA4 FP16 epilogue must use RNE conversion");
        assert!(!asm.contains("v_cvt_pkrtz_f16_f32"), "CDNA4 FP16 epilogue must not truncate");
        assert!(asm.contains("cbsz:0 blgp:0"));
        assert!(asm.contains("cbsz:0 blgp:1"));
        assert!(asm.contains("cbsz:1 blgp:0"));
        assert!(asm.contains("cbsz:1 blgp:1"));
        assert!(!asm.contains("0x7f7f7f7f"), "CDNA4 OCP FP8 must not emit FNUZ SWAR");
        assert!(!asm.contains("s_bitcmp1_b32 s37, 8"), "CDNA4 OCP FP8 must not branch on FNUZ sanitize flag");
        assert_eq!(cdna4_lds_bytes(AsmGemmShape::Tile256x256), 131_072);
        assert_eq!(cdna4_lds_bytes(AsmGemmShape::Tile256x224), 131_072);
        assert_eq!(cdna4_lds_bytes(AsmGemmShape::Tile256x128), 98_304);
        assert_eq!(cdna4_lds_bytes(AsmGemmShape::Tile128x128), 65_536);
        assert_eq!(cdna4_lds_bytes(AsmGemmShape::Tile128x64), 49_152);
        assert_eq!(cdna4_lds_bytes(AsmGemmShape::Tile64x64), 65_536);
        assert_eq!(cdna4_asm_gemm_kernel_metadata_list().len(), 24);
    }

    #[test]
    fn cdna4_asm_gemm_module_assembles_and_disassembles_zero_spill() {
        let _env_lock = crate::llvm_toolchain::read_external_llvm_env_lock();
        let tc = LlvmToolchain::discover();
        if std::env::var("AMDA_DISABLE_EXTERNAL_LLVM").as_deref() == Ok("1")
            || !tc.has_codegen_tools()
            || !tc.has_asm_tools()
        {
            return;
        }
        let llvm = crate::emit_tile_gemm_module_llvm_ir(
            IsaTarget::Gfx950,
            Some(crate::Bf16OperandAbi::I16),
        )
        .expect("gfx950 tile llvm ir");
        let asm = emit_cdna4_asm_gemm_module();
        let hsaco = compile_llvm_ir_and_asm_to_hsaco(
            &llvm,
            &[("cdna4_asm_gemm", &asm)],
            IsaTarget::Gfx950,
        )
        .expect("cdna4_asm_gemm.s must assemble and link cleanly on gfx950");
        let mut metas = crate::tile_module_kernel_metadata_list_for_target(
            IsaTarget::Gfx950,
            Some(crate::Bf16OperandAbi::I16),
        );
        metas.extend(cdna4_asm_gemm_kernel_metadata_list());
        let linked = amda_elf::append_amda_sections_to_hsaco(&hsaco, &metas, None)
            .expect("append amda metadata");
        let img = amda_elf::parse_hsaco(&linked).expect("parse linked HSACO");
        assert_eq!(img.kernels.len(), 91);
        for k in &img.kernels {
            assert_eq!(
                k.private_segment_fixed_size, 0,
                "kernel {} spilled to scratch on gfx950",
                k.name
            );
        }
        let dis = disassemble_hsaco_with_objdump(&linked, IsaTarget::Gfx950)
            .expect("llvm-objdump")
            .expect("disassembly text");
        assert!(dis.contains("v_mfma_f32_32x32x16_f16"));
        assert!(dis.contains("v_mfma_f32_16x16x32_f16"));
        assert!(dis.contains("v_mfma_f32_32x32x64_f8f6f4"));
        assert!(dis.contains("v_mfma_f32_16x16x128_f8f6f4"));
    }
}
