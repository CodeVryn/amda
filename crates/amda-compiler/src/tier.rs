//! Tiered JIT compilation policy and tier selection heuristics.

use crate::backend::{allocate_registers, analyze_divergence, Divergence};
use crate::ir::{
    AddressSpace, AtomicOp, BinOp, IrKernel, IrModule, IrOp, IrOperand, IrType, SpecialReg,
    WaveMode,
};
use amda_elf::IsaTarget;
use std::collections::HashMap;

/// Compilation backend tier used to emit an HSACO artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompileTier {
    /// BarraCUDA-inspired zero-LLVM direct AMDGPU machine-code backend (sub-ms cold compile).
    Tier0Fast,
    /// Full optimizing AMDA Tile/LLVM IR pipeline (for hot kernels, fusion graphs, and Wave64 emulation).
    Tier1Optimizing,
}

impl CompileTier {
    /// Deterministic integer tag included in cache keys.
    pub const fn as_tag(self) -> u8 {
        match self {
            Self::Tier0Fast => 0,
            Self::Tier1Optimizing => 1,
        }
    }

    /// Human-readable tier name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tier0Fast => "tier0-fast-native",
            Self::Tier1Optimizing => "tier1-optimizing-llvm",
        }
    }
}

/// User or runtime policy governing tier selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TierPolicy {
    /// Start cold kernels at Tier 0 and promote to Tier 1 when hot, complex, or fusible.
    Auto,
    /// Force Tier 0 zero-LLVM direct native ISA emission.
    ForceTier0,
    /// Force Tier 1 optimizing LLVM AMDGPU IR pipeline.
    ForceTier1,
}

impl TierPolicy {
    /// Reads `AMDA_TIER` (`auto`, `0`/`tier0`/`fast`, or `1`/`tier1`/`opt`). Defaults to `Auto`.
    pub fn from_env() -> Self {
        match std::env::var("AMDA_TIER")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "0" | "tier0" | "fast" => Self::ForceTier0,
            "1" | "tier1" | "opt" => Self::ForceTier1,
            _ => Self::Auto,
        }
    }
}

/// Reads `AMDA_PROMOTE_THRESHOLD` (number of launches before Tier 0 promotes to Tier 1;
/// `0` promotes immediately on first launch when explicitly configured).
pub fn promote_threshold_from_env() -> u64 {
    std::env::var("AMDA_PROMOTE_THRESHOLD")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(16)
}

/// Maximum IR instruction count kept on Tier 0 before escalating directly to Tier 1.
const TIER0_MAX_INSTS: usize = 256;

const fn is_sub32_ty(ty: IrType) -> bool {
    matches!(
        ty,
        IrType::F16 | IrType::Bf16 | IrType::I8 | IrType::U8 | IrType::I16 | IrType::U16
    )
}

fn operand_needs_tier1(op: &IrOperand) -> bool {
    matches!(
        op,
        IrOperand::Special(SpecialReg::NctaIdX | SpecialReg::NctaIdY | SpecialReg::NctaIdZ)
    )
}

fn inst_has_tier1_special(op: &IrOp) -> bool {
    match op {
        IrOp::Load { base, .. }
        | IrOp::CvtaToGlobal { src: base, .. }
        | IrOp::CvtaToShared { src: base, .. }
        | IrOp::Mov { src: base, .. }
        | IrOp::Cvt { src: base, .. }
        | IrOp::Neg { src: base, .. }
        | IrOp::Abs { src: base, .. }
        | IrOp::UnaryMath { src: base, .. } => operand_needs_tier1(base),
        IrOp::Store { base, src, .. }
        | IrOp::Bin {
            lhs: base,
            rhs: src,
            ..
        }
        | IrOp::Setp {
            lhs: base,
            rhs: src,
            ..
        }
        | IrOp::Selp {
            a: base, b: src, ..
        }
        | IrOp::WarpShuffle {
            src: base,
            lane_delta: src,
            ..
        } => operand_needs_tier1(base) || operand_needs_tier1(src),
        IrOp::Mad { a, b, c, .. }
        | IrOp::Prmt { a, b, sel: c, .. }
        | IrOp::Dp4a { a, b, c, .. }
        | IrOp::Bfe {
            src: a,
            pos: b,
            len: c,
            ..
        } => operand_needs_tier1(a) || operand_needs_tier1(b) || operand_needs_tier1(c),
        IrOp::Bfi {
            insert,
            base,
            pos,
            len,
            ..
        } => {
            operand_needs_tier1(insert)
                || operand_needs_tier1(base)
                || operand_needs_tier1(pos)
                || operand_needs_tier1(len)
        }
        IrOp::Atomic {
            base, val, cmp, ..
        } => {
            operand_needs_tier1(base)
                || operand_needs_tier1(val)
                || cmp.as_ref().is_some_and(operand_needs_tier1)
        }
        IrOp::LoadParam { .. }
        | IrOp::WarpVote { .. }
        | IrOp::Label(_)
        | IrOp::Branch(_)
        | IrOp::Barrier
        | IrOp::MemBar
        | IrOp::Return => false,
        IrOp::MmaSync { .. } | IrOp::CvtFp8x2 { .. } => true,
    }
}

/// Selects the appropriate [`CompileTier`] for an [`IrModule`] given runtime signals.
pub fn select_tier(
    ir: &IrModule,
    policy: TierPolicy,
    launch_count: u64,
    in_fusion_graph: bool,
    promote_threshold: u64,
) -> CompileTier {
    match policy {
        TierPolicy::ForceTier0 => CompileTier::Tier0Fast,
        TierPolicy::ForceTier1 => CompileTier::Tier1Optimizing,
        TierPolicy::Auto => {
            if in_fusion_graph
                || launch_count >= promote_threshold
                || matches!(
                    ir.target,
                    IsaTarget::Gfx1030 | IsaTarget::Gfx1200 | IsaTarget::Gfx1201
                )
            {
                return CompileTier::Tier1Optimizing;
            }
            for k in &ir.kernels {
                if k.wave_mode == WaveMode::EmulatedWave32OnWave64
                    || k.insts.len() > TIER0_MAX_INSTS
                    || kernel_requires_tier1(k, ir.target)
                {
                    return CompileTier::Tier1Optimizing;
                }
            }
            CompileTier::Tier0Fast
        }
    }
}

/// Returns `true` if `kernel` uses PTX `.local` / private scratch memory, which Tier 0 does not
/// lower (it would otherwise encode `LocalOffset` as raw global address `0 + offset`).
pub(crate) fn kernel_uses_local_mem(kernel: &IrKernel) -> bool {
    if kernel.private_bytes > 0 {
        return true;
    }
    kernel.insts.iter().any(|inst| match &inst.op {
        IrOp::Load { space, base, .. } => {
            *space == AddressSpace::Private || matches!(base, IrOperand::LocalOffset(_))
        }
        IrOp::Store {
            space, base, src, ..
        } => {
            *space == AddressSpace::Private
                || matches!(base, IrOperand::LocalOffset(_))
                || matches!(src, IrOperand::LocalOffset(_))
        }
        IrOp::Atomic {
            space,
            base,
            val,
            cmp,
            ..
        } => {
            *space == AddressSpace::Private
                || matches!(base, IrOperand::LocalOffset(_))
                || matches!(val, IrOperand::LocalOffset(_))
                || matches!(cmp, Some(IrOperand::LocalOffset(_)))
        }
        IrOp::CvtaToGlobal { src, .. }
        | IrOp::CvtaToShared { src, .. }
        | IrOp::Mov { src, .. }
        | IrOp::Cvt { src, .. }
        | IrOp::Neg { src, .. }
        | IrOp::Abs { src, .. }
        | IrOp::UnaryMath { src, .. } => matches!(src, IrOperand::LocalOffset(_)),
        IrOp::Bin { lhs, rhs, .. } | IrOp::Setp { lhs, rhs, .. } => {
            matches!(lhs, IrOperand::LocalOffset(_)) || matches!(rhs, IrOperand::LocalOffset(_))
        }
        IrOp::Mad { a, b, c, .. } => {
            matches!(a, IrOperand::LocalOffset(_))
                || matches!(b, IrOperand::LocalOffset(_))
                || matches!(c, IrOperand::LocalOffset(_))
        }
        IrOp::Selp { a, b, .. } => {
            matches!(a, IrOperand::LocalOffset(_)) || matches!(b, IrOperand::LocalOffset(_))
        }
        IrOp::Bfe { src, pos, len, .. } => {
            matches!(src, IrOperand::LocalOffset(_))
                || matches!(pos, IrOperand::LocalOffset(_))
                || matches!(len, IrOperand::LocalOffset(_))
        }
        IrOp::Bfi {
            insert,
            base,
            pos,
            len,
            ..
        } => {
            matches!(insert, IrOperand::LocalOffset(_))
                || matches!(base, IrOperand::LocalOffset(_))
                || matches!(pos, IrOperand::LocalOffset(_))
                || matches!(len, IrOperand::LocalOffset(_))
        }
        IrOp::Prmt { a, b, sel, .. } => {
            matches!(a, IrOperand::LocalOffset(_))
                || matches!(b, IrOperand::LocalOffset(_))
                || matches!(sel, IrOperand::LocalOffset(_))
        }
        IrOp::Dp4a { a, b, c, .. } => {
            matches!(a, IrOperand::LocalOffset(_))
                || matches!(b, IrOperand::LocalOffset(_))
                || matches!(c, IrOperand::LocalOffset(_))
        }
        IrOp::WarpShuffle {
            src, lane_delta, ..
        } => {
            matches!(src, IrOperand::LocalOffset(_))
                || matches!(lane_delta, IrOperand::LocalOffset(_))
        }
        IrOp::CvtFp8x2 { a, b, .. } => {
            matches!(a, IrOperand::LocalOffset(_)) || matches!(b, Some(IrOperand::LocalOffset(_)))
        }
        IrOp::LoadParam { .. }
        | IrOp::Label(_)
        | IrOp::Branch(_)
        | IrOp::Barrier
        | IrOp::MemBar
        | IrOp::WarpVote { .. }
        | IrOp::MmaSync { .. }
        | IrOp::Return => false,
    })
}

fn kernel_requires_tier1(kernel: &IrKernel, target: IsaTarget) -> bool {
    if !kernel.const_data.is_empty()
        || !kernel.llvm_spans.is_empty()
        || kernel_uses_local_mem(kernel)
    {
        return true;
    }

    let is_gfx11 = target.is_gfx11_family();

    for inst in &kernel.insts {
        if inst_has_tier1_special(&inst.op) {
            return true;
        }
        let needs_tier1 = match &inst.op {
            IrOp::LoadParam {
                ty,
                param_idx,
                offset,
                ..
            } => {
                let unaligned = kernel
                    .params
                    .get(*param_idx as usize)
                    .is_some_and(|p| ((p.offset + *offset) & 3) != 0);
                *ty == IrType::F64 || is_sub32_ty(*ty) || unaligned
            }
            IrOp::Mov { ty, .. } | IrOp::Selp { ty, .. } => {
                *ty == IrType::F64 || *ty == IrType::Pred || is_sub32_ty(*ty)
            }
            IrOp::Load { ty, space, .. } => {
                *space == AddressSpace::Constant
                    || matches!(ty, IrType::F64 | IrType::I8 | IrType::U8)
            }
            IrOp::Store { ty, .. } => matches!(ty, IrType::F64 | IrType::I8 | IrType::U8),
            IrOp::Neg { ty, .. }
            | IrOp::Abs { ty, .. }
            | IrOp::Mad { ty, .. }
            | IrOp::UnaryMath { ty, .. } => *ty == IrType::F64 || is_sub32_ty(*ty),
            IrOp::Setp { ty, .. } => {
                *ty == IrType::F64
                    || is_sub32_ty(*ty)
                    || matches!(ty, IrType::U64 | IrType::I64)
            }
            IrOp::Cvt { dst_ty, src_ty, .. } => {
                *dst_ty == IrType::F64
                    || *src_ty == IrType::F64
                    || matches!(dst_ty, IrType::I8 | IrType::U8 | IrType::Bf16)
                    || matches!(src_ty, IrType::I8 | IrType::U8 | IrType::Bf16)
            }
            IrOp::Bin { op, ty, .. } => {
                *ty == IrType::F64
                    || *ty == IrType::Pred
                    || is_sub32_ty(*ty)
                    || *op == BinOp::Rem
                    || (*op == BinOp::Div && *ty != IrType::F32)
                    || (matches!(ty, IrType::U64 | IrType::I64)
                        && !matches!(op, BinOp::Add | BinOp::MulWide))
            }
            IrOp::Bfi { .. }
            | IrOp::Prmt { .. }
            | IrOp::WarpShuffle { .. }
            | IrOp::MmaSync { .. }
            | IrOp::CvtFp8x2 { .. } => true,
            IrOp::Dp4a {
                a_signed, b_signed, ..
            } => !is_gfx11 && (*a_signed != *b_signed),
            IrOp::Atomic { op, ty, .. } => {
                matches!(*op, AtomicOp::Cas | AtomicOp::Inc | AtomicOp::Dec)
                    || matches!(
                        ty,
                        IrType::U64
                            | IrType::I64
                            | IrType::F64
                            | IrType::F32
                            | IrType::F16
                            | IrType::Bf16
                            | IrType::I16
                            | IrType::U16
                            | IrType::I8
                            | IrType::U8
                    )
            }
            _ => false,
        };
        if needs_tier1 {
            return true;
        }
    }

    if has_complex_divergent_cfg(kernel) {
        return true;
    }

    // Kernels with <= 40 virtual registers can need at most 80 physical registers (even if all pairs),
    // which fits inside Tier 0's 86-SGPR / 244-VGPR pools without running linear-scan liveness.
    if kernel.reg_types.len() > 40 && allocate_registers(kernel, target).is_err() {
        return true;
    }

    false
}

/// A divergent back edge needs a single entry save and a single fallthrough
/// restore. An enclosing forward skip has its own save in s[8:9] (#38, #40).
pub(crate) fn has_unsupported_divergent_loop(kernel: &IrKernel) -> bool {
    if !kernel.insts.iter().any(|inst| matches!(inst.op, IrOp::Branch(_))) {
        return false;
    }

    let mut labels = HashMap::new();
    for (pc, inst) in kernel.insts.iter().enumerate() {
        if let IrOp::Label(label) = &inst.op {
            labels.insert(label.as_str(), pc);
        }
    }

    let div = analyze_divergence(kernel);
    let mut edges = Vec::new();
    for (pc, inst) in kernel.insts.iter().enumerate() {
        if let IrOp::Branch(label) = &inst.op {
            let divergent = inst.pred.is_some_and(|pg| {
                div.get(pg.reg as usize) == Some(&Divergence::Divergent)
            });
            let Some(&target) = labels.get(label.as_str()) else {
                if divergent {
                    return true;
                }
                continue;
            };
            // The emitter resolves the back edge to a private label past
            // the entry save. A PTX label must not redirect that fixup.
            if divergent && target <= pc && labels.contains_key(format!("__amda_loop_{label}").as_str()) {
                return true;
            }
            edges.push((pc, target, divergent));
        }
    }

    for &(back, header, divergent) in &edges {
        if !divergent || header > back {
            continue;
        }
        // Only one forward mask can be live across the loop. Check the
        // entire guarded region so no other path can bypass either save,
        // overwrite the guard mask, or enter at its restore.
        let mut guards = edges
            .iter()
            .filter(|&&(from, to, div)| div && from < header && to > back);
        let guard = guards.next();
        if guards.next().is_some() {
            return true;
        }
        let (start, end) = guard.map_or((header, back), |&(from, to, _)| (from + 1, to));
        if edges.iter().any(|edge| {
            let (from, to, _) = *edge;
            from != back && Some(edge) != guard && (start..=end).contains(&to)
        }) {
            return true;
        }

        // Returning lanes would be resurrected on restore. A barrier
        // cannot assume that all waves execute the same iteration count.
        for pc in start..=end {
            match kernel.insts[pc].op {
                IrOp::Branch(_) if pc != back => return true,
                IrOp::Return | IrOp::Barrier => return true,
                _ => {}
            }
        }
    }
    false
}

fn has_complex_divergent_cfg(kernel: &IrKernel) -> bool {
    let mut has_any_branch = false;
    let mut label_pcs = HashMap::new();
    for (pc, inst) in kernel.insts.iter().enumerate() {
        match &inst.op {
            IrOp::Label(lbl) => {
                label_pcs.insert(lbl.as_str(), pc);
            }
            IrOp::Branch(_) => {
                has_any_branch = true;
            }
            _ => {}
        }
    }
    if !has_any_branch {
        return false;
    }

    let div = analyze_divergence(kernel);
    let mut div_spans: Vec<(usize, usize)> = Vec::new();

    for (pc, inst) in kernel.insts.iter().enumerate() {
        if let IrOp::Branch(lbl) = &inst.op {
            let br_div = inst
                .pred
                .and_then(|pg| div.get(pg.reg as usize).copied())
                .unwrap_or(Divergence::Uniform);
            if br_div == Divergence::Divergent {
                let Some(&target_pc) = label_pcs.get(lbl.as_str()) else {
                    return true;
                };
                // Prefer Tier 1 for divergent loops even when forced Tier 0 supports them.
                if target_pc <= pc {
                    return true;
                }
                // Any branch, barrier, or predicated return inside `(pc + 1)..target_pc` indicates
                // nested divergent branches, multi-exit overwrites of `s[8:9]`, `if/else` diamonds
                // (`bra $L_END` jumping over `$L_ELSE`), or loop edges crossing the mask restore.
                for inner in &kernel.insts[(pc + 1)..target_pc] {
                    if matches!(inner.op, IrOp::Branch(_) | IrOp::Barrier)
                        || (matches!(inner.op, IrOp::Return) && inner.pred.is_some())
                    {
                        return true;
                    }
                }
                div_spans.push((pc, target_pc));
            }
        }
    }

    if !div_spans.is_empty() {
        for (pc, inst) in kernel.insts.iter().enumerate() {
            if let IrOp::Branch(lbl) = &inst.op {
                if let Some(&target_pc) = label_pcs.get(lbl.as_str()) {
                    for &(d_start, d_end) in &div_spans {
                        if pc != d_start && target_pc > d_start && target_pc < d_end {
                            return true;
                        }
                    }
                }
            }
        }
    }

    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{lower_ptx_to_ir, parse_ptx};

    fn tier_for_body(body: &str, target: IsaTarget) -> CompileTier {
        let ptx = format!(
            r#"
            .version 7.8
            .target sm_80
            .address_size 64
            .visible .entry k(.param .u64 out_ptr, .param .u32 n) {{
                .reg .pred %p<2>;
                .reg .b32 %r<8>;
                .reg .b64 %rd<6>;
                .reg .f32 %f<6>;
                .reg .f64 %fd<4>;
                ld.param.u64 %rd1, [out_ptr];
                ld.param.u32 %r1, [n];
                mov.u32 %r2, %tid.x;
                cvta.to.global.u64 %rd2, %rd1;
                {body}
                ret;
            }}
            "#
        );
        let parsed = parse_ptx(&ptx).expect("PTX must parse");
        let ir = lower_ptx_to_ir(&parsed, target).expect("IR must lower");
        select_tier(&ir, TierPolicy::Auto, 0, false, 16)
    }

    #[test]
    fn auto_policy_escalates_ieee_64bit_shuffle_bfi_and_cas_ops_to_tier1() {
        for target in [IsaTarget::Gfx1100, IsaTarget::Gfx942] {
            // Simple f32 division and 32-bit integer atomics stay on fast Tier 0
            assert_eq!(
                tier_for_body(
                    "cvt.rn.f32.u32 %f1, %r2;\n div.rn.f32 %f2, %f1, 0f40000000;\n st.global.f32 [%rd2], %f2;",
                    target,
                ),
                CompileTier::Tier0Fast
            );
            assert_eq!(
                tier_for_body("atom.global.min.s32 %r3, [%rd2], %r2;", target),
                CompileTier::Tier0Fast
            );

            // Integer div/rem, F64 arithmetic, bfi, warp shuffle, CAS, and 64-bit atomics escalate to Tier 1
            assert_eq!(
                tier_for_body("div.u32 %r3, %r2, %r1;\n st.global.u32 [%rd2], %r3;", target),
                CompileTier::Tier1Optimizing
            );
            assert_eq!(
                tier_for_body("rem.s32 %r3, %r2, %r1;\n st.global.s32 [%rd2], %r3;", target),
                CompileTier::Tier1Optimizing
            );
            assert_eq!(
                tier_for_body(
                    "ld.global.f64 %fd1, [%rd2];\n add.f64 %fd2, %fd1, %fd1;\n st.global.f64 [%rd2], %fd2;",
                    target,
                ),
                CompileTier::Tier1Optimizing
            );
            assert_eq!(
                tier_for_body("bfi.b32 %r3, %r2, %r1, 4, 8;\n st.global.u32 [%rd2], %r3;", target),
                CompileTier::Tier1Optimizing
            );
            assert_eq!(
                tier_for_body(
                    "shfl.sync.down.b32 %r3, %r2, 1, 31, 0xffffffff;\n st.global.u32 [%rd2], %r3;",
                    target,
                ),
                CompileTier::Tier1Optimizing
            );
            assert_eq!(
                tier_for_body("atom.global.cas.b32 %r3, [%rd2], 0, %r2;", target),
                CompileTier::Tier1Optimizing
            );
            assert_eq!(
                tier_for_body(
                    "cvt.u64.u32 %rd3, %r2;\n atom.global.add.u64 %rd4, [%rd2], %rd3;",
                    target,
                ),
                CompileTier::Tier1Optimizing
            );

            // Mixed-precision f16/bf16 load -> cvt f32 -> f32 ALU -> cvt f16/bf16 -> store stays on Tier 0
            assert_eq!(
                tier_for_body(
                    ".reg .b16 %h<3>;\n ld.global.b16 %h1, [%rd2];\n cvt.f32.f16 %f1, %h1;\n add.f32 %f2, %f1, 0f3f800000;\n cvt.rn.f16.f32 %h2, %f2;\n st.global.b16 [%rd2], %h2;",
                    target,
                ),
                CompileTier::Tier0Fast
            );

            // Sub-32-bit ALU, prmt, nctaid, backward divergent loops, nested divergent branches, and if/else diamonds escalate
            assert_eq!(
                tier_for_body(
                    ".reg .b16 %h<4>;\n ld.global.f16 %h1, [%rd2];\n add.f16 %h2, %h1, %h1;\n st.global.f16 [%rd2], %h2;",
                    target,
                ),
                CompileTier::Tier1Optimizing
            );
            assert_eq!(
                tier_for_body("prmt.b32 %r3, %r2, %r1, 0x3210;\n st.global.u32 [%rd2], %r3;", target),
                CompileTier::Tier1Optimizing
            );
            assert_eq!(
                tier_for_body("mov.u32 %r3, %nctaid.x;\n st.global.u32 [%rd2], %r3;", target),
                CompileTier::Tier1Optimizing
            );
            assert_eq!(
                tier_for_body(
                    "$L_LP:\n add.u32 %r2, %r2, 1;\n setp.lt.u32 %p1, %r2, %r1;\n @%p1 bra $L_LP;\n st.global.u32 [%rd2], %r2;",
                    target,
                ),
                CompileTier::Tier1Optimizing
            );
            assert_eq!(
                tier_for_body(
                    "setp.lt.u32 %p1, %r2, %r1;\n @!%p1 bra $L_ELSE;\n st.global.u32 [%rd2], 1;\n bra $L_JOIN;\n $L_ELSE:\n st.global.u32 [%rd2], 2;\n $L_JOIN:",
                    target,
                ),
                CompileTier::Tier1Optimizing
            );
        }

        // Gfx1030 and Gfx1200/Gfx1201 escalate under Auto
        for target in [IsaTarget::Gfx1030, IsaTarget::Gfx1200, IsaTarget::Gfx1201] {
            assert_eq!(
                tier_for_body("st.global.u32 [%rd2], %r2;", target),
                CompileTier::Tier1Optimizing
            );
        }
    }

    #[test]
    fn local_memory_kernels_escalate_to_tier1_and_fail_tier0() {
        let ptx = concat!(
            ".version 7.8\n",
            ".target sm_80\n",
            ".address_size 64\n",
            ".visible .entry scratch_dyn(.param .u64 out_ptr, .param .u32 k) {\n",
            "  .local .align 4 .b8 arr[64];\n",
            "  .reg .b32 %r<4>;\n",
            "  .reg .b64 %rd<6>;\n",
            "  mov.u32 %r0, %tid.x;\n",
            "  mov.u64 %rd0, arr;\n",
            "  ld.param.u32 %r1, [k];\n",
            "  and.b32 %r1, %r1, 15;\n",
            "  mul.wide.u32 %rd1, %r1, 4;\n",
            "  add.u64 %rd2, %rd0, %rd1;\n",
            "  st.local.u32 [%rd2], %r0;\n",
            "  ld.local.u32 %r2, [%rd2];\n",
            "  ld.param.u64 %rd3, [out_ptr];\n",
            "  cvta.to.global.u64 %rd3, %rd3;\n",
            "  mul.wide.u32 %rd4, %r0, 4;\n",
            "  add.u64 %rd5, %rd3, %rd4;\n",
            "  st.global.u32 [%rd5], %r2;\n",
            "  ret;\n",
            "}\n",
        );
        let parsed = parse_ptx(ptx).expect("parse scratch_dyn");
        for target in [
            IsaTarget::Gfx942,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1151,
            IsaTarget::Gfx1201,
        ] {
            let ir = lower_ptx_to_ir(&parsed, target).expect("lower scratch_dyn");
            assert!(
                kernel_uses_local_mem(&ir.kernels[0]),
                "expected kernel_uses_local_mem on {target}"
            );
            assert_eq!(
                select_tier(&ir, TierPolicy::Auto, 0, false, 16),
                CompileTier::Tier1Optimizing,
                ".local kernel must select Tier 1 on {target}"
            );
            let err = crate::backend::compile_tier0_native(&ir, target)
                .expect_err("Tier 0 must reject .local kernels instead of reading global 0x0");
            assert!(
                err.to_string().contains(".local"),
                "unexpected Tier 0 error on {target}: {err}"
            );
        }
    }
}
