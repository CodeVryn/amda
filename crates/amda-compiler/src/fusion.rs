//! Real cross-kernel IR fusion pass eliminating intermediate global memory round-trips.

use crate::error::CompileError;
use crate::ir::{
    AddressSpace, BinOp, CmpOp, IrInst, IrKernel, IrOp, IrOperand, IrParam, IrPredGuard, IrType,
    SpecialReg, WaveMode,
};
use amda_elf::{KernelArgMetadata, KernelMetadata, ValueKind};
use std::collections::{HashMap, HashSet};

/// Origin parameter index in the producer or consumer kernel before fusion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusedParamSource {
    ProducerParam(u32),
    ConsumerParam(u32),
}

/// Complete output of fusing a producer elementwise kernel with a consumer elementwise kernel.
#[derive(Debug, Clone)]
pub struct FusedKernelPlan {
    pub kernel: IrKernel,
    pub param_sources: Vec<FusedParamSource>,
    pub eliminated_global_stores: usize,
    pub eliminated_global_loads: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum AddrExpr {
    Unknown,
    Imm(i64),
    Param(u32),
    Special(u8),
    Add(Box<AddrExpr>, Box<AddrExpr>),
    Sub(Box<AddrExpr>, Box<AddrExpr>),
    Mul(Box<AddrExpr>, Box<AddrExpr>),
}

const fn is_integer_ir_ty(ty: IrType) -> bool {
    matches!(
        ty,
        IrType::U8
            | IrType::I8
            | IrType::U16
            | IrType::I16
            | IrType::U32
            | IrType::I32
            | IrType::U64
            | IrType::I64
    )
}

const fn special_tag(s: SpecialReg) -> u8 {
    s as u8
}

fn norm_add(a: AddrExpr, b: AddrExpr) -> AddrExpr {
    match (a, b) {
        (AddrExpr::Unknown, _) | (_, AddrExpr::Unknown) => AddrExpr::Unknown,
        (AddrExpr::Imm(0), x) | (x, AddrExpr::Imm(0)) => x,
        (AddrExpr::Imm(x), AddrExpr::Imm(y)) => AddrExpr::Imm(x.wrapping_add(y)),
        (l, r) => {
            if l <= r {
                AddrExpr::Add(Box::new(l), Box::new(r))
            } else {
                AddrExpr::Add(Box::new(r), Box::new(l))
            }
        }
    }
}

fn norm_sub(a: AddrExpr, b: AddrExpr) -> AddrExpr {
    match (a, b) {
        (AddrExpr::Unknown, _) | (_, AddrExpr::Unknown) => AddrExpr::Unknown,
        (x, AddrExpr::Imm(0)) => x,
        (AddrExpr::Imm(x), AddrExpr::Imm(y)) => AddrExpr::Imm(x.wrapping_sub(y)),
        (l, r) => AddrExpr::Sub(Box::new(l), Box::new(r)),
    }
}

fn norm_mul(a: AddrExpr, b: AddrExpr) -> AddrExpr {
    match (a, b) {
        (AddrExpr::Unknown, _) | (_, AddrExpr::Unknown) => AddrExpr::Unknown,
        (AddrExpr::Imm(0), _) | (_, AddrExpr::Imm(0)) => AddrExpr::Imm(0),
        (AddrExpr::Imm(1), x) | (x, AddrExpr::Imm(1)) => x,
        (AddrExpr::Imm(x), AddrExpr::Imm(y)) => AddrExpr::Imm(x.wrapping_mul(y)),
        (l, r) => {
            if l <= r {
                AddrExpr::Mul(Box::new(l), Box::new(r))
            } else {
                AddrExpr::Mul(Box::new(r), Box::new(l))
            }
        }
    }
}

fn eval_operand(op: &IrOperand, reg_expr: &HashMap<u32, AddrExpr>) -> AddrExpr {
    match op {
        IrOperand::Reg(r) => reg_expr.get(r).cloned().unwrap_or(AddrExpr::Unknown),
        IrOperand::Param(p) => AddrExpr::Param(*p),
        IrOperand::ImmU64(v) => AddrExpr::Imm(*v as i64),
        IrOperand::ImmI64(v) => AddrExpr::Imm(*v),
        IrOperand::Special(s) => AddrExpr::Special(special_tag(*s)),
        _ => AddrExpr::Unknown,
    }
}

fn contains_any_param(expr: &AddrExpr) -> bool {
    match expr {
        AddrExpr::Param(_) => true,
        AddrExpr::Add(a, b) | AddrExpr::Sub(a, b) | AddrExpr::Mul(a, b) => {
            contains_any_param(a) || contains_any_param(b)
        }
        AddrExpr::Unknown | AddrExpr::Imm(_) | AddrExpr::Special(_) => false,
    }
}

fn contains_special(expr: &AddrExpr) -> bool {
    match expr {
        AddrExpr::Special(_) => true,
        AddrExpr::Add(a, b) | AddrExpr::Sub(a, b) | AddrExpr::Mul(a, b) => {
            contains_special(a) || contains_special(b)
        }
        AddrExpr::Unknown | AddrExpr::Imm(_) | AddrExpr::Param(_) => false,
    }
}

fn contains_ptr_param(expr: &AddrExpr, kernel: &IrKernel) -> bool {
    match expr {
        AddrExpr::Param(p) => kernel
            .params
            .get(*p as usize)
            .is_some_and(|pm| pm.is_global_ptr),
        AddrExpr::Add(a, b) | AddrExpr::Sub(a, b) | AddrExpr::Mul(a, b) => {
            contains_ptr_param(a, kernel) || contains_ptr_param(b, kernel)
        }
        AddrExpr::Unknown | AddrExpr::Imm(_) | AddrExpr::Special(_) => false,
    }
}

fn strip_param(expr: &AddrExpr, target_param: u32, kernel: &IrKernel) -> Option<AddrExpr> {
    match expr {
        AddrExpr::Unknown => None,
        AddrExpr::Param(p) if *p == target_param => Some(AddrExpr::Imm(0)),
        AddrExpr::Add(l, r) => {
            if !contains_ptr_param(r, kernel) && **r != AddrExpr::Unknown {
                strip_param(l, target_param, kernel).map(|rest| norm_add(rest, (**r).clone()))
            } else if !contains_ptr_param(l, kernel) && **l != AddrExpr::Unknown {
                strip_param(r, target_param, kernel).map(|rest| norm_add((**l).clone(), rest))
            } else {
                None
            }
        }
        AddrExpr::Sub(l, r) => {
            if !contains_ptr_param(r, kernel) && **r != AddrExpr::Unknown {
                strip_param(l, target_param, kernel).map(|rest| norm_sub(rest, (**r).clone()))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn extract_relative_offset(
    addr: &AddrExpr,
    target_param: u32,
    const_off: i64,
    kernel: &IrKernel,
) -> Option<AddrExpr> {
    let stripped = strip_param(addr, target_param, kernel)?;
    let rel = norm_add(stripped, AddrExpr::Imm(const_off));
    if rel == AddrExpr::Unknown || !contains_special(&rel) {
        None
    } else {
        Some(rel)
    }
}

#[derive(Debug, Clone)]
struct KernelAccessSummary {
    stores_by_param: HashMap<u32, Vec<(usize, IrType, Option<AddrExpr>)>>,
    loads_by_param: HashMap<u32, Vec<(usize, IrType, Option<AddrExpr>)>>,
    disallowed_ops: bool,
}

fn origin_of_operand(op: &IrOperand, reg_origin: &HashMap<u32, Option<u32>>) -> Option<u32> {
    match op {
        IrOperand::Reg(r) => reg_origin.get(r).copied().flatten(),
        IrOperand::Param(p) => Some(*p),
        _ => None,
    }
}

fn analyze_kernel_accesses(kernel: &IrKernel) -> KernelAccessSummary {
    let mut reg_origin: HashMap<u32, Option<u32>> = HashMap::new();
    let mut reg_expr: HashMap<u32, AddrExpr> = HashMap::new();
    let mut seen_labels: HashSet<String> = HashSet::new();
    let mut stores_by_param: HashMap<u32, Vec<(usize, IrType, Option<AddrExpr>)>> = HashMap::new();
    let mut loads_by_param: HashMap<u32, Vec<(usize, IrType, Option<AddrExpr>)>> = HashMap::new();
    let mut disallowed_ops = kernel.shared_bytes > 0
        || kernel.private_bytes > 0
        || !kernel.const_data.is_empty()
        || !kernel.llvm_spans.is_empty();

    for (idx, inst) in kernel.insts.iter().enumerate() {
        match &inst.op {
            IrOp::LoadParam {
                dst,
                param_idx,
                offset,
                ..
            } => {
                let p_opt = kernel.params.get(*param_idx as usize);
                if p_opt.is_some_and(|p| p.is_global_ptr && *offset == 0) {
                    reg_origin.insert(*dst, Some(*param_idx));
                    reg_expr.insert(*dst, AddrExpr::Param(*param_idx));
                } else if p_opt.is_some_and(|p| is_integer_ir_ty(p.ty) && *offset == 0) {
                    reg_origin.remove(dst);
                    reg_expr.insert(*dst, AddrExpr::Param(*param_idx));
                } else {
                    reg_origin.remove(dst);
                    reg_expr.insert(*dst, AddrExpr::Unknown);
                }
            }
            IrOp::CvtaToGlobal { dst, src } | IrOp::Mov { dst, src, .. } => {
                let orig = origin_of_operand(src, &reg_origin);
                reg_origin.insert(*dst, orig);
                let expr = eval_operand(src, &reg_expr);
                reg_expr.insert(*dst, expr);
            }
            IrOp::Cvt {
                dst,
                dst_ty,
                src_ty,
                src,
            } => {
                reg_origin.remove(dst);
                if is_integer_ir_ty(*dst_ty) && is_integer_ir_ty(*src_ty) {
                    let expr = eval_operand(src, &reg_expr);
                    reg_expr.insert(*dst, expr);
                } else {
                    reg_expr.insert(*dst, AddrExpr::Unknown);
                }
            }
            IrOp::Bin {
                op,
                dst,
                lhs,
                rhs,
                ..
            } => {
                let orig = if matches!(op, BinOp::Add | BinOp::Sub) {
                    match (
                        origin_of_operand(lhs, &reg_origin),
                        origin_of_operand(rhs, &reg_origin),
                    ) {
                        (Some(p), None) | (None, Some(p)) => Some(p),
                        (Some(a), Some(b)) if a == b => Some(a),
                        _ => None,
                    }
                } else {
                    None
                };
                reg_origin.insert(*dst, orig);

                let l = eval_operand(lhs, &reg_expr);
                let r = eval_operand(rhs, &reg_expr);
                let expr = match op {
                    BinOp::Add => norm_add(l, r),
                    BinOp::Sub => norm_sub(l, r),
                    BinOp::Mul | BinOp::MulWide => norm_mul(l, r),
                    BinOp::Shl => {
                        if let AddrExpr::Imm(k) = r {
                            if (0..63).contains(&k) {
                                norm_mul(l, AddrExpr::Imm(1i64 << k))
                            } else {
                                AddrExpr::Unknown
                            }
                        } else {
                            AddrExpr::Unknown
                        }
                    }
                    _ => AddrExpr::Unknown,
                };
                reg_expr.insert(*dst, expr);
            }
            IrOp::Mad { dst, a, b, c, .. } => {
                reg_origin.remove(dst);
                let ea = eval_operand(a, &reg_expr);
                let eb = eval_operand(b, &reg_expr);
                let ec = eval_operand(c, &reg_expr);
                reg_expr.insert(*dst, norm_add(norm_mul(ea, eb), ec));
            }
            IrOp::Selp { dst, a, b, .. } => {
                let orig = match (
                    origin_of_operand(a, &reg_origin),
                    origin_of_operand(b, &reg_origin),
                ) {
                    (Some(pa), Some(pb)) if pa == pb => Some(pa),
                    _ => None,
                };
                reg_origin.insert(*dst, orig);
                reg_expr.insert(*dst, AddrExpr::Unknown);
            }
            IrOp::Load {
                dst,
                ty,
                space,
                base,
                offset,
            } => {
                if *space == AddressSpace::Shared || *space == AddressSpace::Private {
                    disallowed_ops = true;
                }
                if matches!(space, AddressSpace::Global | AddressSpace::Generic) {
                    if let Some(pidx) = origin_of_operand(base, &reg_origin) {
                        let base_expr = eval_operand(base, &reg_expr);
                        let rel = extract_relative_offset(&base_expr, pidx, *offset, kernel);
                        loads_by_param
                            .entry(pidx)
                            .or_default()
                            .push((idx, *ty, rel));
                    } else {
                        disallowed_ops = true;
                    }
                }
                reg_origin.remove(dst);
                reg_expr.insert(*dst, AddrExpr::Unknown);
            }
            IrOp::Store {
                ty,
                space,
                base,
                offset,
                ..
            } => {
                if *space == AddressSpace::Shared || *space == AddressSpace::Private {
                    disallowed_ops = true;
                }
                if matches!(space, AddressSpace::Global | AddressSpace::Generic) {
                    if let Some(pidx) = origin_of_operand(base, &reg_origin) {
                        let base_expr = eval_operand(base, &reg_expr);
                        let rel = extract_relative_offset(&base_expr, pidx, *offset, kernel);
                        stores_by_param
                            .entry(pidx)
                            .or_default()
                            .push((idx, *ty, rel));
                    } else {
                        disallowed_ops = true;
                    }
                }
            }
            IrOp::Label(lbl) => {
                seen_labels.insert(lbl.clone());
            }
            IrOp::Branch(lbl) => {
                if seen_labels.contains(lbl) {
                    disallowed_ops = true;
                }
            }
            IrOp::Barrier
            | IrOp::Atomic { .. }
            | IrOp::WarpShuffle { .. }
            | IrOp::WarpVote { .. }
            | IrOp::MmaSync { .. }
            | IrOp::CvtFp8x2 { .. } => {
                disallowed_ops = true;
            }
            IrOp::CvtaToShared { dst, .. } => {
                disallowed_ops = true;
                reg_origin.remove(dst);
                reg_expr.insert(*dst, AddrExpr::Unknown);
            }
            IrOp::Neg { dst, .. }
            | IrOp::Abs { dst, .. }
            | IrOp::Setp { dst, .. }
            | IrOp::UnaryMath { dst, .. }
            | IrOp::Bfe { dst, .. }
            | IrOp::Bfi { dst, .. }
            | IrOp::Prmt { dst, .. }
            | IrOp::Dp4a { dst, .. } => {
                reg_origin.remove(dst);
                reg_expr.insert(*dst, AddrExpr::Unknown);
            }
            IrOp::MemBar | IrOp::Return => {}
        }
    }

    KernelAccessSummary {
        stores_by_param,
        loads_by_param,
        disallowed_ops,
    }
}

fn read_global_ptr_from_kernargs(kernel: &IrKernel, param_idx: u32, kernargs: &[u8]) -> Option<u64> {
    let p = kernel.params.get(param_idx as usize)?;
    if !p.is_global_ptr || p.size != 8 {
        return None;
    }
    let start = p.offset as usize;
    let slice = kernargs.get(start..start + 8)?;
    Some(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn has_other_aliased_param(
    kernel: &IrKernel,
    kernargs: &[u8],
    exclude_param: u32,
    target_ptr: u64,
) -> bool {
    kernel.params.iter().enumerate().any(|(i, p)| {
        let idx = i as u32;
        idx != exclude_param
            && p.is_global_ptr
            && read_global_ptr_from_kernargs(kernel, idx, kernargs) == Some(target_ptr)
    })
}

/// Identifies a single intermediate global buffer `(prod_out_param, cons_in_param, device_ptr)`
/// suitable for eliminating its store/load round-trip via cross-kernel fusion.
pub fn find_fusible_buffer_params(
    producer: &IrKernel,
    consumer: &IrKernel,
    prod_kernargs: &[u8],
    cons_kernargs: &[u8],
) -> Option<(u32, u32, u64)> {
    let prod_acc = analyze_kernel_accesses(producer);
    let cons_acc = analyze_kernel_accesses(consumer);
    if prod_acc.disallowed_ops || cons_acc.disallowed_ops {
        return None;
    }

    for (pidx, p_param) in producer.params.iter().enumerate() {
        if !p_param.is_global_ptr {
            continue;
        }
        let pidx_u32 = pidx as u32;
        let Some(stores) = prod_acc.stores_by_param.get(&pidx_u32) else {
            continue;
        };
        if stores.len() != 1 || prod_acc.loads_by_param.contains_key(&pidx_u32) {
            continue;
        }
        let Some(ref prod_off) = stores[0].2 else {
            continue;
        };
        let Some(ptr) = read_global_ptr_from_kernargs(producer, pidx_u32, prod_kernargs) else {
            continue;
        };
        if ptr == 0 || has_other_aliased_param(producer, prod_kernargs, pidx_u32, ptr) {
            continue;
        }

        for (cidx, c_param) in consumer.params.iter().enumerate() {
            if !c_param.is_global_ptr {
                continue;
            }
            let cidx_u32 = cidx as u32;
            let Some(c_ptr) = read_global_ptr_from_kernargs(consumer, cidx_u32, cons_kernargs)
            else {
                continue;
            };
            if c_ptr != ptr || has_other_aliased_param(consumer, cons_kernargs, cidx_u32, ptr) {
                continue;
            }
            let Some(loads) = cons_acc.loads_by_param.get(&cidx_u32) else {
                continue;
            };
            if loads.is_empty() || cons_acc.stores_by_param.contains_key(&cidx_u32) {
                continue;
            }
            if loads
                .iter()
                .all(|(_, ty, off)| *ty == stores[0].1 && off.as_ref() == Some(prod_off))
                && !has_cross_kernel_hazard(
                    producer,
                    consumer,
                    &prod_acc,
                    &cons_acc,
                    prod_kernargs,
                    cons_kernargs,
                    pidx_u32,
                    cidx_u32,
                )
            {
                return Some((pidx_u32, cidx_u32, ptr));
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn has_cross_kernel_hazard(
    producer: &IrKernel,
    consumer: &IrKernel,
    prod_acc: &KernelAccessSummary,
    cons_acc: &KernelAccessSummary,
    prod_kernargs: &[u8],
    cons_kernargs: &[u8],
    prod_out_param: u32,
    cons_in_param: u32,
) -> bool {
    let mut prod_ptrs = Vec::new();
    for (pidx, param) in producer.params.iter().enumerate() {
        let p = pidx as u32;
        if p == prod_out_param || !param.is_global_ptr {
            continue;
        }
        let reads = prod_acc.loads_by_param.contains_key(&p);
        let writes = prod_acc.stores_by_param.contains_key(&p);
        if !reads && !writes {
            continue;
        }
        let Some(p_ptr) = read_global_ptr_from_kernargs(producer, p, prod_kernargs) else {
            return true;
        };
        if p_ptr == 0 {
            return true;
        }
        prod_ptrs.push((p_ptr, writes));
    }

    for (cidx, param) in consumer.params.iter().enumerate() {
        let c = cidx as u32;
        if c == cons_in_param || !param.is_global_ptr {
            continue;
        }
        let c_reads = cons_acc.loads_by_param.contains_key(&c);
        let c_writes = cons_acc.stores_by_param.contains_key(&c);
        if !c_reads && !c_writes {
            continue;
        }
        let Some(c_ptr) = read_global_ptr_from_kernargs(consumer, c, cons_kernargs) else {
            return true;
        };
        if c_ptr == 0 {
            return true;
        }
        for &(p_ptr, p_writes) in &prod_ptrs {
            if p_ptr == c_ptr && (p_writes || c_writes) {
                // Reject WAR (`p_reads && c_writes`), WAW (`p_writes && c_writes`),
                // and unfused RAW (`p_writes && c_reads`); allow pure RAR (`!p_writes && !c_writes`).
                return true;
            }
        }
    }

    false
}

fn shift_operand_regs(op: &IrOperand, reg_offset: u32, param_remap: &HashMap<u32, u32>) -> IrOperand {
    match op {
        IrOperand::Reg(r) => IrOperand::Reg(*r + reg_offset),
        IrOperand::Param(p) => IrOperand::Param(*param_remap.get(p).unwrap_or(p)),
        IrOperand::ImmU64(v) => IrOperand::ImmU64(*v),
        IrOperand::ImmI64(v) => IrOperand::ImmI64(*v),
        IrOperand::ImmF64(v) => IrOperand::ImmF64(*v),
        IrOperand::Special(s) => IrOperand::Special(*s),
        IrOperand::SharedOffset(o) => IrOperand::SharedOffset(*o),
        IrOperand::LocalOffset(o) => IrOperand::LocalOffset(*o),
    }
}

fn remap_inst(
    inst: &IrInst,
    reg_offset: u32,
    param_remap: &HashMap<u32, u32>,
    label_prefix: &str,
    return_target: &str,
) -> IrInst {
    let pred = inst.pred.map(|pg| IrPredGuard {
        reg: pg.reg + reg_offset,
        negated: pg.negated,
    });
    let op = match &inst.op {
        IrOp::LoadParam {
            dst,
            ty,
            param_idx,
            offset,
        } => {
            if let Some(&mapped) = param_remap.get(param_idx) {
                IrOp::LoadParam {
                    dst: *dst + reg_offset,
                    ty: *ty,
                    param_idx: mapped,
                    offset: *offset,
                }
            } else {
                IrOp::Mov {
                    dst: *dst + reg_offset,
                    ty: *ty,
                    src: IrOperand::ImmU64(0),
                }
            }
        }
        IrOp::Load {
            dst,
            ty,
            space,
            base,
            offset,
        } => IrOp::Load {
            dst: *dst + reg_offset,
            ty: *ty,
            space: *space,
            base: shift_operand_regs(base, reg_offset, param_remap),
            offset: *offset,
        },
        IrOp::Store {
            ty,
            space,
            base,
            offset,
            src,
        } => IrOp::Store {
            ty: *ty,
            space: *space,
            base: shift_operand_regs(base, reg_offset, param_remap),
            offset: *offset,
            src: shift_operand_regs(src, reg_offset, param_remap),
        },
        IrOp::CvtaToGlobal { dst, src } => IrOp::CvtaToGlobal {
            dst: *dst + reg_offset,
            src: shift_operand_regs(src, reg_offset, param_remap),
        },
        IrOp::CvtaToShared { dst, src } => IrOp::CvtaToShared {
            dst: *dst + reg_offset,
            src: shift_operand_regs(src, reg_offset, param_remap),
        },
        IrOp::Mov { dst, ty, src } => IrOp::Mov {
            dst: *dst + reg_offset,
            ty: *ty,
            src: shift_operand_regs(src, reg_offset, param_remap),
        },
        IrOp::Cvt {
            dst,
            dst_ty,
            src_ty,
            src,
        } => IrOp::Cvt {
            dst: *dst + reg_offset,
            dst_ty: *dst_ty,
            src_ty: *src_ty,
            src: shift_operand_regs(src, reg_offset, param_remap),
        },
        IrOp::Neg { dst, ty, src } => IrOp::Neg {
            dst: *dst + reg_offset,
            ty: *ty,
            src: shift_operand_regs(src, reg_offset, param_remap),
        },
        IrOp::Abs { dst, ty, src } => IrOp::Abs {
            dst: *dst + reg_offset,
            ty: *ty,
            src: shift_operand_regs(src, reg_offset, param_remap),
        },
        IrOp::Bin {
            op,
            dst,
            ty,
            lhs,
            rhs,
        } => IrOp::Bin {
            op: *op,
            dst: *dst + reg_offset,
            ty: *ty,
            lhs: shift_operand_regs(lhs, reg_offset, param_remap),
            rhs: shift_operand_regs(rhs, reg_offset, param_remap),
        },
        IrOp::Mad { dst, ty, a, b, c } => IrOp::Mad {
            dst: *dst + reg_offset,
            ty: *ty,
            a: shift_operand_regs(a, reg_offset, param_remap),
            b: shift_operand_regs(b, reg_offset, param_remap),
            c: shift_operand_regs(c, reg_offset, param_remap),
        },
        IrOp::Setp {
            cmp,
            dst,
            ty,
            lhs,
            rhs,
        } => IrOp::Setp {
            cmp: *cmp,
            dst: *dst + reg_offset,
            ty: *ty,
            lhs: shift_operand_regs(lhs, reg_offset, param_remap),
            rhs: shift_operand_regs(rhs, reg_offset, param_remap),
        },
        IrOp::Selp {
            dst,
            ty,
            a,
            b,
            pred,
        } => IrOp::Selp {
            dst: *dst + reg_offset,
            ty: *ty,
            a: shift_operand_regs(a, reg_offset, param_remap),
            b: shift_operand_regs(b, reg_offset, param_remap),
            pred: *pred + reg_offset,
        },
        IrOp::Label(lbl) => IrOp::Label(format!("{label_prefix}{lbl}")),
        IrOp::Branch(lbl) => IrOp::Branch(format!("{label_prefix}{lbl}")),
        IrOp::Barrier => IrOp::Barrier,
        IrOp::MemBar => IrOp::MemBar,
        IrOp::UnaryMath { op, dst, ty, src } => IrOp::UnaryMath {
            op: *op,
            dst: *dst + reg_offset,
            ty: *ty,
            src: shift_operand_regs(src, reg_offset, param_remap),
        },
        IrOp::Bfe {
            dst,
            signed,
            src,
            pos,
            len,
        } => IrOp::Bfe {
            dst: *dst + reg_offset,
            signed: *signed,
            src: shift_operand_regs(src, reg_offset, param_remap),
            pos: shift_operand_regs(pos, reg_offset, param_remap),
            len: shift_operand_regs(len, reg_offset, param_remap),
        },
        IrOp::Bfi {
            dst,
            insert,
            base,
            pos,
            len,
        } => IrOp::Bfi {
            dst: *dst + reg_offset,
            insert: shift_operand_regs(insert, reg_offset, param_remap),
            base: shift_operand_regs(base, reg_offset, param_remap),
            pos: shift_operand_regs(pos, reg_offset, param_remap),
            len: shift_operand_regs(len, reg_offset, param_remap),
        },
        IrOp::Prmt { dst, a, b, sel } => IrOp::Prmt {
            dst: *dst + reg_offset,
            a: shift_operand_regs(a, reg_offset, param_remap),
            b: shift_operand_regs(b, reg_offset, param_remap),
            sel: shift_operand_regs(sel, reg_offset, param_remap),
        },
        IrOp::Dp4a {
            dst,
            a_signed,
            b_signed,
            a,
            b,
            c,
        } => IrOp::Dp4a {
            dst: *dst + reg_offset,
            a_signed: *a_signed,
            b_signed: *b_signed,
            a: shift_operand_regs(a, reg_offset, param_remap),
            b: shift_operand_regs(b, reg_offset, param_remap),
            c: shift_operand_regs(c, reg_offset, param_remap),
        },
        IrOp::Atomic {
            op,
            dst,
            ty,
            space,
            base,
            offset,
            val,
            cmp,
        } => IrOp::Atomic {
            op: *op,
            dst: dst.map(|d| d + reg_offset),
            ty: *ty,
            space: *space,
            base: shift_operand_regs(base, reg_offset, param_remap),
            offset: *offset,
            val: shift_operand_regs(val, reg_offset, param_remap),
            cmp: cmp
                .as_ref()
                .map(|c| shift_operand_regs(c, reg_offset, param_remap)),
        },
        IrOp::WarpShuffle {
            dst,
            mode,
            src,
            lane_delta,
            width,
        } => IrOp::WarpShuffle {
            dst: *dst + reg_offset,
            mode: *mode,
            src: shift_operand_regs(src, reg_offset, param_remap),
            lane_delta: shift_operand_regs(lane_delta, reg_offset, param_remap),
            width: *width,
        },
        IrOp::WarpVote {
            mode,
            dst,
            pred: vpred,
            negated,
        } => IrOp::WarpVote {
            mode: *mode,
            dst: *dst + reg_offset,
            pred: *vpred + reg_offset,
            negated: *negated,
        },
        IrOp::MmaSync { kind, dsts, a, b, c } => IrOp::MmaSync {
            kind: *kind,
            dsts: dsts.map(|r| r + reg_offset),
            a: a.map(|r| r + reg_offset),
            b: b.map(|r| r + reg_offset),
            c: c.map(|r| r + reg_offset),
        },
        IrOp::CvtFp8x2 { op, dst, a, b } => IrOp::CvtFp8x2 {
            op: *op,
            dst: *dst + reg_offset,
            a: shift_operand_regs(a, reg_offset, param_remap),
            b: b.as_ref().map(|x| shift_operand_regs(x, reg_offset, param_remap)),
        },
        IrOp::Return => IrOp::Branch(return_target.to_owned()),
    };
    IrInst { pred, op }
}

const fn align_up(val: u32, align: u32) -> u32 {
    if align <= 1 {
        val
    } else if align.is_power_of_two() {
        (val + align - 1) & !(align - 1)
    } else {
        let rem = val % align;
        if rem == 0 {
            val
        } else {
            val + (align - rem)
        }
    }
}

/// Fuses two compatible elementwise kernels (`producer` -> `consumer`), eliminating
/// the intermediate global memory store/load round-trip via an SSA bridge register.
pub fn fuse_elementwise_kernels(
    producer: &IrKernel,
    consumer: &IrKernel,
    producer_out_param: u32,
    consumer_in_param: u32,
) -> Result<FusedKernelPlan, CompileError> {
    if (producer_out_param as usize) >= producer.params.len() {
        return Err(CompileError::LoweringError(
            "producer_out_param out of range".to_owned(),
        ));
    }
    if (consumer_in_param as usize) >= consumer.params.len() {
        return Err(CompileError::LoweringError(
            "consumer_in_param out of range".to_owned(),
        ));
    }

    let prod_acc = analyze_kernel_accesses(producer);
    let cons_acc = analyze_kernel_accesses(consumer);
    if prod_acc.disallowed_ops || cons_acc.disallowed_ops {
        return Err(CompileError::LoweringError(
            "fusion rejected: kernels with shared/local/barrier/atomic/warp ops are not fusible"
                .to_owned(),
        ));
    }
    if prod_acc.loads_by_param.contains_key(&producer_out_param) {
        return Err(CompileError::LoweringError(
            "fusion rejected: producer reads from producer_out_param".to_owned(),
        ));
    }
    let prod_stores = prod_acc
        .stores_by_param
        .get(&producer_out_param)
        .ok_or_else(|| {
            CompileError::LoweringError(
                "fusion rejected: producer never stores to producer_out_param".to_owned(),
            )
        })?;
    if prod_stores.len() != 1 {
        return Err(CompileError::LoweringError(
            "fusion rejected: producer must have exactly one store to producer_out_param"
                .to_owned(),
        ));
    }

    if cons_acc.stores_by_param.contains_key(&consumer_in_param) {
        return Err(CompileError::LoweringError(
            "fusion rejected: consumer writes back to consumer_in_param".to_owned(),
        ));
    }
    let cons_loads = cons_acc
        .loads_by_param
        .get(&consumer_in_param)
        .ok_or_else(|| {
            CompileError::LoweringError(
                "fusion rejected: consumer never loads from consumer_in_param".to_owned(),
            )
        })?;

    let (prod_store_idx, prod_val_ty, prod_off_opt) = &prod_stores[0];
    let prod_store_idx = *prod_store_idx;
    let prod_val_ty = *prod_val_ty;
    let prod_off = prod_off_opt.as_ref().ok_or_else(|| {
        CompileError::LoweringError(
            "fusion rejected: producer store address is not statically thread-indexed".to_owned(),
        )
    })?;
    if contains_any_param(prod_off)
        || cons_loads
            .iter()
            .any(|(_, lt, loff)| *lt != prod_val_ty || loff.as_ref() != Some(prod_off))
    {
        return Err(CompileError::LoweringError(
            "fusion rejected: producer store and consumer load types or index expressions differ"
                .to_owned(),
        ));
    }

    let mut prod_param_remap = HashMap::new();
    let mut cons_param_remap = HashMap::new();
    let mut fused_params = Vec::new();
    let mut arg_metas = Vec::new();
    let mut param_sources = Vec::new();
    let mut offset = 0u32;

    for (idx, p) in producer.params.iter().enumerate() {
        let idx_u32 = idx as u32;
        if idx_u32 == producer_out_param {
            continue;
        }
        let fused_idx = fused_params.len() as u32;
        prod_param_remap.insert(idx_u32, fused_idx);
        param_sources.push(FusedParamSource::ProducerParam(idx_u32));

        let align = p.align.max(1);
        offset = align_up(offset, align);
        let name = format!("p{idx_u32}_{}", p.name);
        fused_params.push(IrParam {
            name: name.clone(),
            ty: p.ty,
            offset,
            size: p.size,
            align,
            is_global_ptr: p.is_global_ptr,
        });
        arg_metas.push(KernelArgMetadata {
            name,
            offset,
            size: p.size,
            value_kind: if p.is_global_ptr {
                ValueKind::GlobalBuffer
            } else {
                ValueKind::ByValue
            },
        });
        offset += p.size;
    }

    for (idx, p) in consumer.params.iter().enumerate() {
        let idx_u32 = idx as u32;
        if idx_u32 == consumer_in_param {
            continue;
        }
        let fused_idx = fused_params.len() as u32;
        cons_param_remap.insert(idx_u32, fused_idx);
        param_sources.push(FusedParamSource::ConsumerParam(idx_u32));

        let align = p.align.max(1);
        offset = align_up(offset, align);
        let name = format!("c{idx_u32}_{}", p.name);
        fused_params.push(IrParam {
            name: name.clone(),
            ty: p.ty,
            offset,
            size: p.size,
            align,
            is_global_ptr: p.is_global_ptr,
        });
        arg_metas.push(KernelArgMetadata {
            name,
            offset,
            size: p.size,
            value_kind: if p.is_global_ptr {
                ValueKind::GlobalBuffer
            } else {
                ValueKind::ByValue
            },
        });
        offset += p.size;
    }

    let kernarg_segment_size = align_up(offset, 8);
    let fused_name = format!("{}_fused_{}", producer.name, consumer.name);

    // Virtual registers: [producer regs] + [v_bridge, v_prod_wrote] + [consumer regs shifted]
    let v_bridge = producer.reg_types.len() as u32;
    let v_prod_wrote = v_bridge + 1;
    let cons_reg_offset = v_bridge + 2;

    let mut reg_types = producer.reg_types.clone();
    reg_types.push(prod_val_ty);
    reg_types.push(IrType::Pred);
    reg_types.extend_from_slice(&consumer.reg_types);

    let cons_load_set: HashMap<usize, IrType> = cons_loads
        .iter()
        .map(|(idx, ty, _)| (*idx, *ty))
        .collect();
    let mut fused_insts =
        Vec::with_capacity(producer.insts.len() + consumer.insts.len() + 8);

    fused_insts.push(IrInst {
        pred: None,
        op: IrOp::Mov {
            dst: v_prod_wrote,
            ty: IrType::Pred,
            src: IrOperand::ImmU64(0),
        },
    });

    for (idx, inst) in producer.insts.iter().enumerate() {
        if idx == prod_store_idx {
            if let IrOp::Store { ty, src, .. } = &inst.op {
                let mapped_src = shift_operand_regs(src, 0, &prod_param_remap);
                fused_insts.push(IrInst {
                    pred: inst.pred,
                    op: IrOp::Mov {
                        dst: v_bridge,
                        ty: *ty,
                        src: mapped_src,
                    },
                });
                fused_insts.push(IrInst {
                    pred: inst.pred,
                    op: IrOp::Mov {
                        dst: v_prod_wrote,
                        ty: IrType::Pred,
                        src: IrOperand::ImmU64(1),
                    },
                });
                continue;
            }
        }
        fused_insts.push(remap_inst(inst, 0, &prod_param_remap, "__p_", "__fuse_join"));
    }

    fused_insts.push(IrInst {
        pred: None,
        op: IrOp::Label("__fuse_join".to_owned()),
    });
    fused_insts.push(IrInst {
        pred: Some(IrPredGuard {
            reg: v_prod_wrote,
            negated: true,
        }),
        op: IrOp::Branch("__fuse_exit".to_owned()),
    });

    for (idx, inst) in consumer.insts.iter().enumerate() {
        if let Some(&load_ty) = cons_load_set.get(&idx) {
            if let IrOp::Load { dst, .. } = &inst.op {
                fused_insts.push(IrInst {
                    pred: inst.pred.map(|pg| IrPredGuard {
                        reg: pg.reg + cons_reg_offset,
                        negated: pg.negated,
                    }),
                    op: IrOp::Mov {
                        dst: *dst + cons_reg_offset,
                        ty: load_ty,
                        src: IrOperand::Reg(v_bridge),
                    },
                });
                continue;
            }
        }
        fused_insts.push(remap_inst(
            inst,
            cons_reg_offset,
            &cons_param_remap,
            "__c_",
            "__fuse_exit",
        ));
    }

    fused_insts.push(IrInst {
        pred: None,
        op: IrOp::Label("__fuse_exit".to_owned()),
    });
    fused_insts.push(IrInst {
        pred: None,
        op: IrOp::Return,
    });

    let wave_mode = if producer.wave_mode == WaveMode::EmulatedWave32OnWave64
        || consumer.wave_mode == WaveMode::EmulatedWave32OnWave64
    {
        WaveMode::EmulatedWave32OnWave64
    } else {
        producer.wave_mode
    };

    let metadata = KernelMetadata {
        name: fused_name.clone(),
        symbol: format!("{fused_name}.kd"),
        kernarg_segment_size,
        group_segment_fixed_size: 0,
        private_segment_fixed_size: 0,
        wavefront_size: producer.metadata.wavefront_size,
        max_flat_workgroup_size: producer
            .metadata
            .max_flat_workgroup_size
            .min(consumer.metadata.max_flat_workgroup_size),
        args: arg_metas,
    };

    Ok(FusedKernelPlan {
        kernel: IrKernel {
            name: fused_name,
            params: fused_params,
            reg_types,
            shared_bytes: 0,
            private_bytes: 0,
            wave_mode,
            insts: fused_insts,
            metadata,
            const_data: Vec::new(),
            llvm_spans: Vec::new(),
            vec4_global_pcs: Vec::new(),
            atomic_modes: Vec::new(),
        },
        param_sources,
        eliminated_global_stores: 1,
        eliminated_global_loads: cons_loads.len(),
    })
}

/// Packs merged kernarg bytes for a fused kernel from the original producer & consumer kernargs.
pub fn pack_fused_kernargs(
    plan: &FusedKernelPlan,
    producer: &IrKernel,
    consumer: &IrKernel,
    prod_kernargs: &[u8],
    cons_kernargs: &[u8],
) -> Result<Vec<u8>, CompileError> {
    let mut buf = vec![0u8; plan.kernel.metadata.kernarg_segment_size as usize];
    for (fused_idx, &src) in plan.param_sources.iter().enumerate() {
        let dst_arg = plan.kernel.metadata.args.get(fused_idx).ok_or_else(|| {
            CompileError::LoweringError("fused metadata arg count mismatch".to_owned())
        })?;
        let (src_param, src_bytes) = match src {
            FusedParamSource::ProducerParam(i) => (
                producer.params.get(i as usize).ok_or_else(|| {
                    CompileError::LoweringError("producer param index out of bounds".to_owned())
                })?,
                prod_kernargs,
            ),
            FusedParamSource::ConsumerParam(i) => (
                consumer.params.get(i as usize).ok_or_else(|| {
                    CompileError::LoweringError("consumer param index out of bounds".to_owned())
                })?,
                cons_kernargs,
            ),
        };
        let s_start = src_param.offset as usize;
        let s_end = s_start + src_param.size as usize;
        let slice = src_bytes.get(s_start..s_end).ok_or_else(|| {
            CompileError::LoweringError("source kernarg slice out of bounds".to_owned())
        })?;
        let d_start = dst_arg.offset as usize;
        let d_end = d_start + dst_arg.size as usize;
        buf[d_start..d_end].copy_from_slice(slice);
    }
    Ok(buf)
}

/// Matched consumer epilogue (`D = act(C + bias)`) for fusing into a preceding GEMM node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemmEpilogueMatch {
    /// Final output device pointer (`D_ptr`) written by the consumer.
    pub out_ptr: u64,
    /// Optional bias vector device pointer (`0` when no bias is added).
    pub bias_ptr: u64,
    /// Packed `amda_gemm_lt_*` / `amda_tile*_gemm_lt_*` `flags` bitmask:
    /// bit 0 (`1`) = ReLU, bit 4 (`16`) = Bias, bits 5..6 = bias dtype (`0`=f32, `1`=f16, `2`=bf16),
    /// bit 7 (`128`) = bias indexed by column.
    pub lt_flags: u32,
}

type Affine2D = (i64, i64, i64, i64, i64); // (tid.x, ctaid.x, tid.y, ctaid.y, const)

fn read_scalar_param_i64(kernel: &IrKernel, kernargs: &[u8], idx: u32) -> Option<i64> {
    let p = kernel.params.get(idx as usize)?;
    if p.is_global_ptr {
        return None;
    }
    let s = p.offset as usize;
    let slice = kernargs.get(s..s.checked_add(p.size as usize)?)?;
    match (p.ty, p.size) {
        (IrType::I32, 4) => Some(i64::from(i32::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3],
        ]))),
        (_, 4) => Some(i64::from(u32::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3],
        ]))),
        (IrType::I64, 8) => Some(i64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ])),
        (_, 8) => i64::try_from(u64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]))
        .ok(),
        _ => None,
    }
}

fn read_ptr_param_u64(kernel: &IrKernel, kernargs: &[u8], idx: u32) -> Option<u64> {
    let p = kernel.params.get(idx as usize)?;
    if !p.is_global_ptr || p.size != 8 {
        return None;
    }
    let s = p.offset as usize;
    let slice = kernargs.get(s..s + 8)?;
    Some(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn eval_affine_2d(
    expr: &AddrExpr,
    kernel: &IrKernel,
    kernargs: &[u8],
    block_dim: [u32; 3],
) -> Option<Affine2D> {
    match expr {
        AddrExpr::Unknown => None,
        AddrExpr::Imm(k) => Some((0, 0, 0, 0, *k)),
        AddrExpr::Param(p) => Some((0, 0, 0, 0, read_scalar_param_i64(kernel, kernargs, *p)?)),
        AddrExpr::Special(tag) => {
            if *tag == special_tag(SpecialReg::TidX) {
                Some((1, 0, 0, 0, 0))
            } else if *tag == special_tag(SpecialReg::CtaIdX) {
                Some((0, 1, 0, 0, 0))
            } else if *tag == special_tag(SpecialReg::NtidX) {
                Some((0, 0, 0, 0, i64::from(block_dim[0])))
            } else if *tag == special_tag(SpecialReg::TidY) {
                Some((0, 0, 1, 0, 0))
            } else if *tag == special_tag(SpecialReg::CtaIdY) {
                Some((0, 0, 0, 1, 0))
            } else if *tag == special_tag(SpecialReg::NtidY) {
                Some((0, 0, 0, 0, i64::from(block_dim[1])))
            } else if *tag == special_tag(SpecialReg::TidZ)
                || *tag == special_tag(SpecialReg::CtaIdZ)
            {
                Some((0, 0, 0, 0, 0))
            } else if *tag == special_tag(SpecialReg::NtidZ) {
                Some((0, 0, 0, 0, 1))
            } else {
                None
            }
        }
        AddrExpr::Add(a, b) => {
            let l = eval_affine_2d(a, kernel, kernargs, block_dim)?;
            let r = eval_affine_2d(b, kernel, kernargs, block_dim)?;
            Some((
                l.0.checked_add(r.0)?,
                l.1.checked_add(r.1)?,
                l.2.checked_add(r.2)?,
                l.3.checked_add(r.3)?,
                l.4.checked_add(r.4)?,
            ))
        }
        AddrExpr::Sub(a, b) => {
            let l = eval_affine_2d(a, kernel, kernargs, block_dim)?;
            let r = eval_affine_2d(b, kernel, kernargs, block_dim)?;
            Some((
                l.0.checked_sub(r.0)?,
                l.1.checked_sub(r.1)?,
                l.2.checked_sub(r.2)?,
                l.3.checked_sub(r.3)?,
                l.4.checked_sub(r.4)?,
            ))
        }
        AddrExpr::Mul(a, b) => {
            let l = eval_affine_2d(a, kernel, kernargs, block_dim)?;
            let r = eval_affine_2d(b, kernel, kernargs, block_dim)?;
            if (l.0, l.1, l.2, l.3) == (0, 0, 0, 0) {
                Some((
                    r.0.checked_mul(l.4)?,
                    r.1.checked_mul(l.4)?,
                    r.2.checked_mul(l.4)?,
                    r.3.checked_mul(l.4)?,
                    r.4.checked_mul(l.4)?,
                ))
            } else if (r.0, r.1, r.2, r.3) == (0, 0, 0, 0) {
                Some((
                    l.0.checked_mul(r.4)?,
                    l.1.checked_mul(r.4)?,
                    l.2.checked_mul(r.4)?,
                    l.3.checked_mul(r.4)?,
                    l.4.checked_mul(r.4)?,
                ))
            } else {
                None
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EpiVal {
    In,
    Bias,
    Zero,
    InPlusBias,
    ReluIn,
    ReluInPlusBias,
    Unknown,
}

#[derive(Clone, Copy, Debug)]
enum EpiPred {
    GtZero(EpiVal),
    LtZero(EpiVal),
}

/// Analyzes `consumer` to check whether it computes `D = act(C + bias)` (`ReLU`, `Bias`, or
/// `Bias + ReLU`) over the full `m x n` column-major output of a preceding GEMM writing `gemm_c_ptr`.
#[allow(clippy::too_many_arguments)]
pub fn match_gemm_epilogue_consumer(
    consumer: &IrKernel,
    cons_kernargs: &[u8],
    cons_grid: [u32; 3],
    cons_block: [u32; 3],
    gemm_c_ptr: u64,
    m: u32,
    n: u32,
    gemm_out_ty: IrType,
) -> Option<GemmEpilogueMatch> {
    if m == 0
        || n == 0
        || gemm_c_ptr == 0
        || cons_grid.contains(&0)
        || cons_block.contains(&0)
        || cons_grid[2] != 1
        || cons_block[2] != 1
    {
        return None;
    }
    let elem_bytes = i64::from(gemm_out_ty.byte_size());
    if !matches!(gemm_out_ty, IrType::F32 | IrType::F16 | IrType::Bf16) || elem_bytes <= 0 {
        return None;
    }

    let summary = analyze_kernel_accesses(consumer);
    if summary.disallowed_ops || summary.stores_by_param.len() != 1 {
        return None;
    }
    let (&out_param, out_stores) = summary.stores_by_param.iter().next()?;
    if out_stores.len() != 1 {
        return None;
    }
    let (store_pc, store_ty, ref store_off_opt) = out_stores[0];
    if store_ty != gemm_out_ty {
        return None;
    }
    let store_off = store_off_opt.as_ref()?;
    let out_ptr = read_ptr_param_u64(consumer, cons_kernargs, out_param)?;
    if out_ptr == 0 {
        return None;
    }

    let mut all_loads: Vec<(u32, usize, IrType, &AddrExpr)> = Vec::new();
    for (&p, loads) in &summary.loads_by_param {
        for (pc, ty, off_opt) in loads {
            all_loads.push((p, *pc, *ty, off_opt.as_ref()?));
        }
    }
    if all_loads.is_empty() || all_loads.len() > 2 {
        return None;
    }

    let in_pos = all_loads.iter().position(|&(p, _, ty, off)| {
        ty == gemm_out_ty
            && off == store_off
            && read_ptr_param_u64(consumer, cons_kernargs, p) == Some(gemm_c_ptr)
    })?;
    let (in_param, in_pc, _, _) = all_loads[in_pos];
    let bias_entry = if all_loads.len() == 2 {
        let b = all_loads[1 - in_pos];
        if b.0 == in_param || b.0 == out_param {
            return None;
        }
        Some(b)
    } else {
        None
    };

    let bx = i64::from(cons_block[0]);
    let by = i64::from(cons_block[1]);
    let total_elems = u64::from(m) * u64::from(n);
    let store_aff = eval_affine_2d(store_off, consumer, cons_kernargs, cons_block)?;
    let is_1d = cons_grid[1] == 1 && cons_block[1] == 1;

    if is_1d {
        if u64::from(cons_grid[0]) * u64::from(cons_block[0]) < total_elems {
            return None;
        }
        if store_aff != (elem_bytes, elem_bytes * bx, 0, 0, 0) {
            return None;
        }
    } else {
        if u64::from(cons_grid[0]) * u64::from(cons_block[0]) < u64::from(m)
            || u64::from(cons_grid[1]) * u64::from(cons_block[1]) < u64::from(n)
        {
            return None;
        }
        let m64 = i64::from(m);
        if store_aff != (elem_bytes, elem_bytes * bx, elem_bytes * m64, elem_bytes * m64 * by, 0) {
            return None;
        }
    }

    let mut bias_ptr = 0u64;
    let mut bias_type_code = 0u32;
    let mut bias_by_col = false;
    let bias_pc = if let Some((b_param, b_pc, b_ty, b_off)) = bias_entry {
        bias_ptr = read_ptr_param_u64(consumer, cons_kernargs, b_param)?;
        if bias_ptr == 0 || bias_ptr == gemm_c_ptr || bias_ptr == out_ptr {
            return None;
        }
        bias_type_code = match b_ty {
            IrType::F32 => 0,
            IrType::F16 => 1,
            IrType::Bf16 => 2,
            _ => return None,
        };
        let bb = i64::from(b_ty.byte_size());
        let b_aff = eval_affine_2d(b_off, consumer, cons_kernargs, cons_block)?;
        if is_1d {
            if n == 1 && b_aff == (bb, bb * bx, 0, 0, 0) {
                bias_by_col = false;
            } else if m == 1 && b_aff == (bb, bb * bx, 0, 0, 0) {
                bias_by_col = true;
            } else {
                return None;
            }
        } else if b_aff == (bb, bb * bx, 0, 0, 0) {
            bias_by_col = false;
        } else if b_aff == (0, 0, bb, bb * by, 0) {
            bias_by_col = true;
        } else {
            return None;
        }
        Some(b_pc)
    } else {
        None
    };

    // Ensure any scalar parameter bounds check covers the full GEMM output domain, and all
    // branches jump forward to an exit tail after `store_pc`.
    if consumer.insts.get(store_pc)?.pred.is_some() {
        return None;
    }
    let mut label_pcs: HashMap<&str, usize> = HashMap::new();
    for (idx, inst) in consumer.insts.iter().enumerate() {
        if let IrOp::Label(lbl) = &inst.op {
            label_pcs.insert(lbl.as_str(), idx);
        }
    }
    for (idx, inst) in consumer.insts.iter().enumerate() {
        if let IrOp::Branch(lbl) = &inst.op {
            let &target_pc = label_pcs.get(lbl.as_str())?;
            if target_pc <= store_pc || target_pc <= idx {
                return None;
            }
            for tail in &consumer.insts[target_pc..] {
                if !matches!(tail.op, IrOp::Label(_) | IrOp::Return) {
                    return None;
                }
            }
        }
    }
    for param in &consumer.params {
        if !param.is_global_ptr && matches!(param.ty, IrType::U32 | IrType::I32 | IrType::U64 | IrType::I64) {
            let s = param.offset as usize;
            if let Some(slice) = cons_kernargs.get(s..s + param.size as usize) {
                let val = match param.size {
                    4 => i64::from(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]])),
                    8 => i64::try_from(u64::from_le_bytes([
                        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6],
                        slice[7],
                    ]))
                    .unwrap_or(0),
                    _ => 0,
                };
                let min_req = if is_1d {
                    total_elems as i64
                } else {
                    i64::from(m.min(n))
                };
                if val < min_req {
                    return None;
                }
            }
        }
    }

    // Symbolic dataflow evaluation of the scalar epilogue value stored at `store_pc`.
    let mut vals: HashMap<u32, EpiVal> = HashMap::new();
    let mut preds: HashMap<u32, EpiPred> = HashMap::new();
    let eval_val = |op: &IrOperand, map: &HashMap<u32, EpiVal>| -> EpiVal {
        match op {
            IrOperand::Reg(r) => map.get(r).copied().unwrap_or(EpiVal::Unknown),
            IrOperand::ImmF64(v) if *v == 0.0 => EpiVal::Zero,
            IrOperand::ImmU64(0) | IrOperand::ImmI64(0) => EpiVal::Zero,
            _ => EpiVal::Unknown,
        }
    };
    let make_relu = |v: EpiVal| -> EpiVal {
        match v {
            EpiVal::In => EpiVal::ReluIn,
            EpiVal::InPlusBias => EpiVal::ReluInPlusBias,
            _ => EpiVal::Unknown,
        }
    };

    for (pc, inst) in consumer.insts.iter().enumerate() {
        if pc > store_pc {
            break;
        }
        if inst.pred.is_some() && !matches!(inst.op, IrOp::Branch(_)) {
            return None;
        }
        match &inst.op {
            IrOp::Load { dst, .. } if pc == in_pc => {
                vals.insert(*dst, EpiVal::In);
            }
            IrOp::Load { dst, .. } if Some(pc) == bias_pc => {
                vals.insert(*dst, EpiVal::Bias);
            }
            IrOp::Mov { dst, src, .. } => {
                let v = eval_val(src, &vals);
                vals.insert(*dst, v);
            }
            IrOp::Cvt {
                dst,
                dst_ty,
                src_ty,
                src,
            } => {
                let v = if matches!(dst_ty, IrType::F32 | IrType::F16 | IrType::Bf16)
                    && matches!(src_ty, IrType::F32 | IrType::F16 | IrType::Bf16)
                {
                    eval_val(src, &vals)
                } else {
                    EpiVal::Unknown
                };
                vals.insert(*dst, v);
            }
            IrOp::Bin {
                op,
                dst,
                ty,
                lhs,
                rhs,
            } => {
                let l = eval_val(lhs, &vals);
                let r = eval_val(rhs, &vals);
                let res = if matches!(ty, IrType::F32 | IrType::F16) {
                    match op {
                        BinOp::Add => match (l, r) {
                            (EpiVal::In, EpiVal::Bias) | (EpiVal::Bias, EpiVal::In) => {
                                EpiVal::InPlusBias
                            }
                            (x, EpiVal::Zero) | (EpiVal::Zero, x) => x,
                            _ => EpiVal::Unknown,
                        },
                        BinOp::Max => match (l, r) {
                            (x, EpiVal::Zero) | (EpiVal::Zero, x) => make_relu(x),
                            _ => EpiVal::Unknown,
                        },
                        _ => EpiVal::Unknown,
                    }
                } else {
                    EpiVal::Unknown
                };
                vals.insert(*dst, res);
            }
            IrOp::Setp {
                cmp,
                dst,
                ty,
                lhs,
                rhs,
            } => {
                preds.remove(dst);
                if matches!(ty, IrType::F32 | IrType::F16) {
                    let l = eval_val(lhs, &vals);
                    let r = eval_val(rhs, &vals);
                    match (cmp, l, r) {
                        (CmpOp::Gt | CmpOp::Ge, x, EpiVal::Zero)
                        | (CmpOp::Lt | CmpOp::Le, EpiVal::Zero, x) => {
                            preds.insert(*dst, EpiPred::GtZero(x));
                        }
                        (CmpOp::Lt | CmpOp::Le, x, EpiVal::Zero)
                        | (CmpOp::Gt | CmpOp::Ge, EpiVal::Zero, x) => {
                            preds.insert(*dst, EpiPred::LtZero(x));
                        }
                        _ => {}
                    }
                }
            }
            IrOp::Selp {
                dst, a, b, pred, ..
            } => {
                let va = eval_val(a, &vals);
                let vb = eval_val(b, &vals);
                let out_v = match preds.get(pred).copied() {
                    Some(EpiPred::GtZero(x)) if va == x && vb == EpiVal::Zero => make_relu(x),
                    Some(EpiPred::LtZero(x)) if va == EpiVal::Zero && vb == x => make_relu(x),
                    _ => EpiVal::Unknown,
                };
                vals.insert(*dst, out_v);
            }
            IrOp::Store { src, .. } if pc == store_pc => {
                let stored = eval_val(src, &vals);
                let lt_flags = match (stored, bias_pc.is_some()) {
                    (EpiVal::ReluIn, false) => 1u32,
                    (EpiVal::InPlusBias, true) => {
                        16u32 | (bias_type_code << 5) | if bias_by_col { 128 } else { 0 }
                    }
                    (EpiVal::ReluInPlusBias, true) => {
                        1u32 | 16u32 | (bias_type_code << 5) | if bias_by_col { 128 } else { 0 }
                    }
                    _ => return None,
                };
                return Some(GemmEpilogueMatch {
                    out_ptr,
                    bias_ptr,
                    lt_flags,
                });
            }
            _ => {}
        }
    }
    None
}

/// Emits a self-contained Tier-0-compatible PTX module defining `amda_gemm_lt_fused_{f32,f16,bf16}`
/// with the exact 21-argument `cublasLt` ABI (`tile_lt_gemm_kernel_args()`), used by graph fusion
/// when CDNA Matrix-Core `amda_tile*_gemm_lt_*` is unavailable (e.g. F32, RDNA, or `MockBackend`).
pub fn emit_portable_gemm_lt_ptx(operand_ty: IrType) -> Option<(String, &'static str)> {
    use std::fmt::Write as _;
    let (kname, es, ld_a, ld_b) = match operand_ty {
        IrType::F32 => (
            "amda_gemm_lt_fused_f32",
            2u32,
            "ld.global.f32 %f5, [%rd27];",
            "ld.global.f32 %f6, [%rd28];",
        ),
        IrType::F16 => (
            "amda_gemm_lt_fused_f16",
            1u32,
            "ld.global.f16 %h0, [%rd27];\n    cvt.f32.f16 %f5, %h0;",
            "ld.global.f16 %h0, [%rd28];\n    cvt.f32.f16 %f6, %h0;",
        ),
        IrType::Bf16 => (
            "amda_gemm_lt_fused_bf16",
            1u32,
            "ld.global.bf16 %h0, [%rd27];\n    cvt.f32.bf16 %f5, %h0;",
            "ld.global.bf16 %h0, [%rd28];\n    cvt.f32.bf16 %f6, %h0;",
        ),
        _ => return None,
    };

    let mut out = String::with_capacity(4096);
    let _ = write!(
        out,
        ".version 7.8\n.target sm_80\n.address_size 64\n\n\
         .visible .entry {kname}(\n    \
         .param .u64 A_ptr,\n    .param .u64 B_ptr,\n    .param .u64 C_ptr,\n    \
         .param .u32 m,\n    .param .u32 n,\n    .param .u32 k,\n    \
         .param .u32 lda,\n    .param .u32 ldb,\n    .param .u32 ldc,\n    \
         .param .u64 stride_a,\n    .param .u64 stride_b,\n    .param .u64 stride_c,\n    \
         .param .u32 trans_a,\n    .param .u32 trans_b,\n    \
         .param .f32 alpha,\n    .param .f32 beta,\n    \
         .param .u32 out_kind,\n    .param .u64 bias_ptr,\n    \
         .param .u64 a_scale_ptr,\n    .param .u64 b_scale_ptr,\n    .param .u32 flags\n)\n{{\n    \
         .reg .pred %p<16>;\n    .reg .b16 %h<4>;\n    .reg .f32 %f<16>;\n    \
         .reg .b32 %r<32>;\n    .reg .b64 %rd<36>;\n\n    \
         mov.u32 %r12, %ctaid.x;\n    mov.u32 %r13, %ntid.x;\n    mov.u32 %r14, %tid.x;\n    \
         mad.lo.u32 %r1, %r12, %r13, %r14;\n    \
         mov.u32 %r12, %ctaid.y;\n    mov.u32 %r13, %ntid.y;\n    mov.u32 %r14, %tid.y;\n    \
         mad.lo.u32 %r2, %r12, %r13, %r14;\n    \
         ld.param.u32 %r3, [m];\n    ld.param.u32 %r4, [n];\n    ld.param.u32 %r5, [k];\n    \
         setp.ge.u32 %p1, %r1, %r3;\n    @%p1 bra $L_EXIT;\n    \
         setp.ge.u32 %p1, %r2, %r4;\n    @%p1 bra $L_EXIT;\n\n    \
         ld.param.u64 %rd1, [A_ptr];\n    ld.param.u64 %rd2, [B_ptr];\n    ld.param.u64 %rd3, [C_ptr];\n    \
         cvta.to.global.u64 %rd1, %rd1;\n    cvta.to.global.u64 %rd2, %rd2;\n    cvta.to.global.u64 %rd3, %rd3;\n    \
         ld.param.u32 %r6, [lda];\n    ld.param.u32 %r7, [ldb];\n    ld.param.u32 %r8, [ldc];\n    \
         ld.param.u64 %rd10, [stride_a];\n    ld.param.u64 %rd11, [stride_b];\n    ld.param.u64 %rd12, [stride_c];\n    \
         mov.u32 %r9, %ctaid.z;\n    cvt.u64.u32 %rd9, %r9;\n    \
         mul.lo.u64 %rd13, %rd9, %rd10;\n    mul.lo.u64 %rd14, %rd9, %rd11;\n    mul.lo.u64 %rd15, %rd9, %rd12;\n    \
         ld.param.u32 %r10, [trans_a];\n    ld.param.u32 %r11, [trans_b];\n    \
         setp.ne.u32 %p2, %r10, 0;\n    setp.ne.u32 %p3, %r11, 0;\n    \
         ld.param.f32 %f1, [alpha];\n    ld.param.f32 %f2, [beta];\n\n    \
         mov.f32 %f4, 0f00000000;\n    mov.u32 %r15, 0;\n\
         $L_K:\n    setp.ge.u32 %p1, %r15, %r5;\n    @%p1 bra $L_EPI;\n    \
         mul.wide.u32 %rd16, %r15, %r6;\n    cvt.u64.u32 %rd17, %r1;\n    add.u64 %rd16, %rd16, %rd17;\n    \
         mul.wide.u32 %rd18, %r1, %r6;\n    cvt.u64.u32 %rd19, %r15;\n    add.u64 %rd18, %rd18, %rd19;\n    \
         selp.u64 %rd20, %rd18, %rd16, %p2;\n    add.u64 %rd20, %rd20, %rd13;\n    \
         shl.b64 %rd20, %rd20, {es};\n    add.u64 %rd27, %rd1, %rd20;\n    {ld_a}\n    \
         mul.wide.u32 %rd16, %r2, %r7;\n    add.u64 %rd16, %rd16, %rd19;\n    \
         mul.wide.u32 %rd18, %r15, %r7;\n    cvt.u64.u32 %rd17, %r2;\n    add.u64 %rd18, %rd18, %rd17;\n    \
         selp.u64 %rd20, %rd18, %rd16, %p3;\n    add.u64 %rd20, %rd20, %rd14;\n    \
         shl.b64 %rd20, %rd20, {es};\n    add.u64 %rd28, %rd2, %rd20;\n    {ld_b}\n    \
         fma.rn.f32 %f4, %f5, %f6, %f4;\n    add.u32 %r15, %r15, 1;\n    bra $L_K;\n\n\
         $L_EPI:\n    mul.f32 %f4, %f4, %f1;\n    \
         mul.wide.u32 %rd20, %r2, %r8;\n    cvt.u64.u32 %rd21, %r1;\n    \
         add.u64 %rd20, %rd20, %rd21;\n    add.u64 %rd20, %rd20, %rd15;\n    \
         ld.param.u32 %r16, [out_kind];\n    setp.eq.u32 %p4, %r16, 1;\n    setp.eq.u32 %p5, %r16, 2;\n    \
         shl.b64 %rd22, %rd20, 2;\n    add.u64 %rd22, %rd3, %rd22;\n    \
         shl.b64 %rd23, %rd20, 1;\n    add.u64 %rd23, %rd3, %rd23;\n    \
         setp.eq.f32 %p6, %f2, 0f00000000;\n    @%p6 bra $L_NOBETA;\n    \
         @%p4 bra $L_BLF;\n    @%p5 bra $L_BLB;\n    \
         ld.global.f16 %h1, [%rd23];\n    cvt.f32.f16 %f7, %h1;\n    bra $L_BMA;\n\
         $L_BLB:\n    ld.global.bf16 %h1, [%rd23];\n    cvt.f32.bf16 %f7, %h1;\n    bra $L_BMA;\n\
         $L_BLF:\n    ld.global.f32 %f7, [%rd22];\n\
         $L_BMA:\n    fma.rn.f32 %f4, %f2, %f7, %f4;\n\
         $L_NOBETA:\n    ld.param.u32 %r17, [flags];\n    \
         and.b32 %r18, %r17, 16;\n    setp.eq.u32 %p7, %r18, 0;\n    @%p7 bra $L_NOBIAS;\n    \
         ld.param.u64 %rd24, [bias_ptr];\n    setp.eq.u64 %p7, %rd24, 0;\n    @%p7 bra $L_NOBIAS;\n    \
         cvta.to.global.u64 %rd24, %rd24;\n    \
         and.b32 %r18, %r17, 128;\n    setp.ne.u32 %p8, %r18, 0;\n    \
         selp.u32 %r19, %r2, %r1, %p8;\n    cvt.u64.u32 %rd25, %r19;\n    \
         shr.u32 %r18, %r17, 5;\n    and.b32 %r18, %r18, 3;\n    \
         setp.eq.u32 %p9, %r18, 1;\n    setp.eq.u32 %p10, %r18, 2;\n    \
         @%p9 bra $L_BIH;\n    @%p10 bra $L_BIB;\n    \
         shl.b64 %rd26, %rd25, 2;\n    add.u64 %rd26, %rd24, %rd26;\n    ld.global.f32 %f8, [%rd26];\n    bra $L_BIA;\n\
         $L_BIH:\n    shl.b64 %rd26, %rd25, 1;\n    add.u64 %rd26, %rd24, %rd26;\n    ld.global.f16 %h2, [%rd26];\n    cvt.f32.f16 %f8, %h2;\n    bra $L_BIA;\n\
         $L_BIB:\n    shl.b64 %rd26, %rd25, 1;\n    add.u64 %rd26, %rd24, %rd26;\n    ld.global.bf16 %h2, [%rd26];\n    cvt.f32.bf16 %f8, %h2;\n\
         $L_BIA:\n    add.f32 %f4, %f4, %f8;\n\
         $L_NOBIAS:\n    and.b32 %r18, %r17, 15;\n    setp.eq.u32 %p11, %r18, 1;\n    \
         @%p11 max.f32 %f4, %f4, 0f00000000;\n    \
         @%p4 bra $L_STF;\n    @%p5 bra $L_STB;\n    \
         cvt.rn.f16.f32 %h3, %f4;\n    st.global.f16 [%rd23], %h3;\n    bra $L_EXIT;\n\
         $L_STB:\n    cvt.rn.bf16.f32 %h3, %f4;\n    st.global.bf16 [%rd23], %h3;\n    bra $L_EXIT;\n\
         $L_STF:\n    st.global.f32 [%rd22], %f4;\n\
         $L_EXIT:\n    ret;\n}}\n"
    );
    Some((out, kname))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        compile_tier0_native, emit_llvm_ir, lower_ptx_to_ir, parse_ptx, validate_llvm_ir,
        verify_encoded_machine_code, IrModule,
    };
    use amda_elf::IsaTarget;

    const VADD_PTX: &str = r#"
        .version 7.8
        .target sm_80
        .address_size 64
        .visible .entry vadd(
            .param .u64 a,
            .param .u64 b,
            .param .u64 tmp,
            .param .u32 n
        ) {
            .reg .pred %p<2>;
            .reg .f32 %f<4>;
            .reg .b32 %r<6>;
            .reg .b64 %rd<10>;
            ld.param.u64 %rd1, [a];
            ld.param.u64 %rd2, [b];
            ld.param.u64 %rd3, [tmp];
            ld.param.u32 %r1, [n];
            mov.u32 %r2, %ctaid.x;
            mov.u32 %r3, %ntid.x;
            mov.u32 %r4, %tid.x;
            mad.lo.s32 %r5, %r2, %r3, %r4;
            setp.ge.s32 %p1, %r5, %r1;
            @%p1 bra $L_EXIT;
            cvta.to.global.u64 %rd4, %rd1;
            cvta.to.global.u64 %rd5, %rd2;
            cvta.to.global.u64 %rd6, %rd3;
            mul.wide.s32 %rd7, %r5, 4;
            add.s64 %rd8, %rd4, %rd7;
            add.s64 %rd9, %rd5, %rd7;
            ld.global.f32 %f1, [%rd8];
            ld.global.f32 %f2, [%rd9];
            add.f32 %f3, %f1, %f2;
            add.s64 %rd8, %rd6, %rd7;
            st.global.f32 [%rd8], %f3;
        $L_EXIT:
            ret;
        }
    "#;

    const SCALE_BIAS_PTX: &str = r#"
        .version 7.8
        .target sm_80
        .address_size 64
        .visible .entry scale_bias(
            .param .u64 tmp,
            .param .u64 out,
            .param .f32 scale,
            .param .f32 bias,
            .param .u32 n
        ) {
            .reg .pred %p<2>;
            .reg .f32 %f<5>;
            .reg .b32 %r<6>;
            .reg .b64 %rd<8>;
            ld.param.u64 %rd1, [tmp];
            ld.param.u64 %rd2, [out];
            ld.param.f32 %f1, [scale];
            ld.param.f32 %f2, [bias];
            ld.param.u32 %r1, [n];
            mov.u32 %r2, %ctaid.x;
            mov.u32 %r3, %ntid.x;
            mov.u32 %r4, %tid.x;
            mad.lo.s32 %r5, %r2, %r3, %r4;
            setp.ge.s32 %p1, %r5, %r1;
            @%p1 bra $L_EXIT;
            cvta.to.global.u64 %rd3, %rd1;
            cvta.to.global.u64 %rd4, %rd2;
            mul.wide.s32 %rd5, %r5, 4;
            add.s64 %rd6, %rd3, %rd5;
            ld.global.f32 %f3, [%rd6];
            fma.rn.f32 %f4, %f3, %f1, %f2;
            add.s64 %rd7, %rd4, %rd5;
            st.global.f32 [%rd7], %f4;
        $L_EXIT:
            ret;
        }
    "#;

    const SHARED_PTX: &str = r#"
        .version 7.8
        .target sm_80
        .address_size 64
        .visible .entry uses_smem(.param .u64 a, .param .u64 b) {
            .shared .b8 sm[64];
            .reg .f32 %f<2>;
            .reg .b32 %r<2>;
            .reg .b64 %rd<3>;
            ld.param.u64 %rd1, [a];
            cvta.to.global.u64 %rd2, %rd1;
            ld.global.f32 %f1, [%rd2];
            mov.u32 %r1, sm;
            st.shared.f32 [%r1], %f1;
            bar.sync 0;
            ret;
        }
    "#;

    #[test]
    fn fuse_elementwise_kernels_compiles_for_all_targets() {
        let p_mod = parse_ptx(VADD_PTX).expect("parse producer");
        let c_mod = parse_ptx(SCALE_BIAS_PTX).expect("parse consumer");

        for target in [IsaTarget::Gfx1100, IsaTarget::Gfx1103, IsaTarget::Gfx942] {
            let p_ir = lower_ptx_to_ir(&p_mod, target).expect("lower producer");
            let c_ir = lower_ptx_to_ir(&c_mod, target).expect("lower consumer");

            let plan = fuse_elementwise_kernels(&p_ir.kernels[0], &c_ir.kernels[0], 2, 0)
                .expect("fusion should succeed");
            assert_eq!(plan.eliminated_global_stores, 1);
            assert_eq!(plan.eliminated_global_loads, 1);
            assert_eq!(plan.kernel.params.len(), 7);

            let fused_mod = IrModule {
                target,
                kernels: vec![plan.kernel.clone()],
            };
            let llvm = emit_llvm_ir(&fused_mod, target);
            validate_llvm_ir(&llvm).expect("fused LLVM IR validates");

            let native = compile_tier0_native(&fused_mod, target).expect("fused Tier 0 compiles");
            let decoded = verify_encoded_machine_code(&native.kernels[0].machine_code, target)
                .expect("fused ISA decodes");
            assert!(!decoded.is_empty());
        }
    }

    #[test]
    fn rejects_non_fusible_shared_memory_kernels() {
        let s_mod = parse_ptx(SHARED_PTX).expect("parse shared");
        let c_mod = parse_ptx(SCALE_BIAS_PTX).expect("parse consumer");
        let s_ir = lower_ptx_to_ir(&s_mod, IsaTarget::Gfx1100).expect("lower shared");
        let c_ir = lower_ptx_to_ir(&c_mod, IsaTarget::Gfx1100).expect("lower consumer");
        assert!(fuse_elementwise_kernels(&s_ir.kernels[0], &c_ir.kernels[0], 1, 0).is_err());
    }

    #[test]
    fn rejects_looped_kernels() {
        const LOOPED_CONSUMER_PTX: &str = r#"
            .version 7.8
            .target sm_80
            .address_size 64
            .visible .entry looped_cons(
                .param .u64 tmp,
                .param .u64 out,
                .param .u32 n
            ) {
                .reg .pred %p<2>;
                .reg .f32 %f<3>;
                .reg .b32 %r<5>;
                .reg .b64 %rd<7>;
                ld.param.u64 %rd1, [tmp];
                ld.param.u64 %rd2, [out];
                ld.param.u32 %r1, [n];
                mov.u32 %r2, %ctaid.x;
                mov.u32 %r3, %ntid.x;
                mov.u32 %r4, %tid.x;
                mad.lo.s32 %r0, %r2, %r3, %r4;
                setp.ge.s32 %p1, %r0, %r1;
                @%p1 bra $L_EXIT;
                cvta.to.global.u64 %rd3, %rd1;
                cvta.to.global.u64 %rd4, %rd2;
                mul.wide.s32 %rd5, %r0, 4;
                add.s64 %rd6, %rd3, %rd5;
                mov.f32 %f1, 0f00000000;
            $L_LOOP:
                ld.global.f32 %f2, [%rd6];
                add.f32 %f1, %f1, %f2;
                sub.s32 %r1, %r1, 1;
                setp.gt.s32 %p1, %r1, 0;
                @%p1 bra $L_LOOP;
                add.s64 %rd6, %rd4, %rd5;
                st.global.f32 [%rd6], %f1;
            $L_EXIT:
                ret;
            }
        "#;
        let p_mod = parse_ptx(VADD_PTX).expect("parse producer");
        let l_mod = parse_ptx(LOOPED_CONSUMER_PTX).expect("parse looped");
        let p_ir = lower_ptx_to_ir(&p_mod, IsaTarget::Gfx1100).expect("lower producer");
        let l_ir = lower_ptx_to_ir(&l_mod, IsaTarget::Gfx1100).expect("lower looped");
        assert!(fuse_elementwise_kernels(&p_ir.kernels[0], &l_ir.kernels[0], 2, 0).is_err());
    }

    #[test]
    fn rejects_shifted_stencil_offset_consumer() {
        const STENCIL_CONSUMER_PTX: &str = r#"
            .version 7.8
            .target sm_80
            .address_size 64
            .visible .entry stencil_cons(
                .param .u64 tmp,
                .param .u64 out,
                .param .f32 scale,
                .param .f32 bias,
                .param .u32 n
            ) {
                .reg .pred %p<2>;
                .reg .f32 %f<5>;
                .reg .b32 %r<6>;
                .reg .b64 %rd<8>;
                ld.param.u64 %rd1, [tmp];
                ld.param.u64 %rd2, [out];
                ld.param.f32 %f1, [scale];
                ld.param.f32 %f2, [bias];
                ld.param.u32 %r1, [n];
                mov.u32 %r2, %ctaid.x;
                mov.u32 %r3, %ntid.x;
                mov.u32 %r4, %tid.x;
                mad.lo.s32 %r5, %r2, %r3, %r4;
                setp.ge.s32 %p1, %r5, %r1;
                @%p1 bra $L_EXIT;
                cvta.to.global.u64 %rd3, %rd1;
                cvta.to.global.u64 %rd4, %rd2;
                mul.wide.s32 %rd5, %r5, 4;
                add.s64 %rd6, %rd3, %rd5;
                ld.global.f32 %f3, [%rd6 + 4];
                fma.rn.f32 %f4, %f3, %f1, %f2;
                add.s64 %rd7, %rd4, %rd5;
                st.global.f32 [%rd7], %f4;
            $L_EXIT:
                ret;
            }
        "#;
        let p_mod = parse_ptx(VADD_PTX).expect("parse producer");
        let c_mod = parse_ptx(STENCIL_CONSUMER_PTX).expect("parse stencil");
        let p_ir = lower_ptx_to_ir(&p_mod, IsaTarget::Gfx1100).expect("lower producer");
        let c_ir = lower_ptx_to_ir(&c_mod, IsaTarget::Gfx1100).expect("lower stencil");
        assert!(fuse_elementwise_kernels(&p_ir.kernels[0], &c_ir.kernels[0], 2, 0).is_err());
    }

    #[test]
    fn rejects_aliased_in_place_pointer_params() {
        let p_mod = parse_ptx(VADD_PTX).expect("parse producer");
        let c_mod = parse_ptx(SCALE_BIAS_PTX).expect("parse consumer");
        let p_ir = lower_ptx_to_ir(&p_mod, IsaTarget::Gfx1100).expect("lower producer");
        let c_ir = lower_ptx_to_ir(&c_mod, IsaTarget::Gfx1100).expect("lower consumer");
        let prod = &p_ir.kernels[0];
        let cons = &c_ir.kernels[0];

        let mut prod_ka = vec![0u8; prod.metadata.kernarg_segment_size as usize];
        let mut cons_ka = vec![0u8; cons.metadata.kernarg_segment_size as usize];
        let ptr_a = 0x1000_0000u64;
        let ptr_b = 0x2000_0000u64;
        let ptr_tmp = 0x3000_0000u64;
        let ptr_out = 0x4000_0000u64;

        let write_u64 = |buf: &mut [u8], off: u32, val: u64| {
            let s = off as usize;
            buf[s..s + 8].copy_from_slice(&val.to_le_bytes());
        };

        // Case 1: producer input `a` aliases `tmp` -> must refuse fusion.
        write_u64(&mut prod_ka, prod.params[0].offset, ptr_tmp);
        write_u64(&mut prod_ka, prod.params[1].offset, ptr_b);
        write_u64(&mut prod_ka, prod.params[2].offset, ptr_tmp);
        write_u64(&mut cons_ka, cons.params[0].offset, ptr_tmp);
        write_u64(&mut cons_ka, cons.params[1].offset, ptr_out);
        assert_eq!(
            find_fusible_buffer_params(prod, cons, &prod_ka, &cons_ka),
            None
        );

        // Case 2: producer disjoint, consumer output `out` aliases `tmp` -> must refuse fusion.
        write_u64(&mut prod_ka, prod.params[0].offset, ptr_a);
        write_u64(&mut cons_ka, cons.params[1].offset, ptr_tmp);
        assert_eq!(
            find_fusible_buffer_params(prod, cons, &prod_ka, &cons_ka),
            None
        );

        // Case 3: cross-parameter WAR (`consumer` output `out` overwrites `producer` input `a`) -> must refuse!
        write_u64(&mut prod_ka, prod.params[0].offset, ptr_a);
        write_u64(&mut prod_ka, prod.params[1].offset, ptr_b);
        write_u64(&mut prod_ka, prod.params[2].offset, ptr_tmp);
        write_u64(&mut cons_ka, cons.params[0].offset, ptr_tmp);
        write_u64(&mut cons_ka, cons.params[1].offset, ptr_a);
        assert_eq!(
            find_fusible_buffer_params(prod, cons, &prod_ka, &cons_ka),
            None
        );

        // Case 4: disjoint -> allowed.
        write_u64(&mut cons_ka, cons.params[1].offset, ptr_out);
        assert_eq!(
            find_fusible_buffer_params(prod, cons, &prod_ka, &cons_ka),
            Some((2, 0, ptr_tmp))
        );
    }
}
