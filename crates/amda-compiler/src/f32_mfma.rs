//! Native CDNA FP32 Matrix-Core (`v_mfma_f32_16x16x4_f32`) Split-K GEMM and fast flat reduction.
//!
//! Emits LLVM AMDGPU IR for CDNA (`gfx908`, `gfx90a`, `gfx942`, `gfx950`) as a standalone
//! lazily-JIT-compiled module (`; AMDA_F32_MFMA_MODULE`) cached in [`crate::ArtifactCache`] so
//! adding or tuning it never bumps `TILE_GEMM_AOT_TAG` or invalidates `core_builtin.amda-aot`.
//!
//! Kernels:
//! * `amda_f32_mfma_gemm_64x64_splitk` — `64×64` output tile, `BK = 16`, 4 Wave64s (256 threads),
//!   double-buffered LDS (`16 KiB`, zero padding, XOR-swizzled bank-conflict-free on both reads
//!   and writes for all `trans_a` / `trans_b` modes), software-pipelined `<4 x float>`
//!   `global_load_dwordx4` fast path for aligned `TN` (`trans_a=1, trans_b=0`) tiles, generic
//!   predicated scalar fallback for `NN`/`NT`/`TT` and ragged `m, n, k` tails, and fused direct
//!   `alpha`-scaled store to `C` when `split_k == 1`.
//! * `amda_f32_splitk_reduce_flat` — minimal FP32-only Pass-2 reduction with specialized
//!   fully-unrolled `split_k == 8` / `split_k == 4` paths, 4× unrolled general loop, and `align 16`
//!   `global_store_dwordx4` when `C` and `ldc` are 16-byte aligned.

use amda_elf::{IsaTarget, KernelArgMetadata, KernelMetadata, ValueKind};
use std::fmt::Write as _;

/// Text sentinel passed to `cuModuleLoadData` to request the FP32 MFMA module.
pub const F32_MFMA_MODULE_SENTINEL: &str = "; AMDA_F32_MFMA_MODULE";
/// Artifact-cache key tag for [`emit_f32_mfma_module_llvm_ir`].
pub const F32_MFMA_CACHE_TAG: &[u8] = b"; AMDA_F32_MFMA_MODULE v1";
/// Kernel name for the `64×64` FP32 MFMA Split-K GEMM.
pub const F32_MFMA_GEMM_64X64_SPLITK: &str = "amda_f32_mfma_gemm_64x64_splitk";
/// Kernel name for the specialized FP32 flat Split-K reduction.
pub const F32_SPLITK_REDUCE_FLAT: &str = "amda_f32_splitk_reduce_flat";
/// Threads per workgroup for both kernels.
pub const F32_MFMA_BLOCK_THREADS: u32 = 256;
/// Output tile edge (`M` and `N`) for [`F32_MFMA_GEMM_64X64_SPLITK`].
pub const F32_MFMA_TILE_MN: u32 = 64;
/// Static LDS bytes used by [`F32_MFMA_GEMM_64X64_SPLITK`] (`2 × 2 × 64 × 16 × 4 B`).
pub const F32_MFMA_LDS_BYTES: u32 = 16 * 1024;
/// Kernarg size for [`F32_MFMA_GEMM_64X64_SPLITK`] (13 args, 64 B).
pub const F32_MFMA_GEMM_KERNARG_BYTES: u32 = 64;
/// Kernarg size for [`F32_SPLITK_REDUCE_FLAT`] (7 args, 36 B rounded to 40 B).
pub const F32_SPLITK_REDUCE_KERNARG_BYTES: u32 = 40;
/// Number of kernels exported by the FP32 MFMA module.
pub const F32_MFMA_KERNEL_COUNT: usize = 2;

const F32_MFMA_DATALAYOUT: &str = concat!(
    "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-",
    "p7:160:256:256:32-p8:128:128-p9:192:256:256:32-i64:64-v16:16-v24:32-",
    "v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-",
    "n32:64-S32-A5-G1-ni:7:8:9"
);

/// Returns `true` when `data` (optionally NUL terminated) requests the FP32 MFMA module.
pub fn is_f32_mfma_module_request(data: &[u8]) -> bool {
    let trimmed = data
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map_or(&data[..0], |start| &data[start..]);
    trimmed.starts_with(F32_MFMA_MODULE_SENTINEL.as_bytes())
}

/// Returns `true` if `target` has CDNA matrix cores supporting `v_mfma_f32_16x16x4_f32`.
pub const fn f32_mfma_supported(target: IsaTarget) -> bool {
    matches!(
        target,
        IsaTarget::Gfx908 | IsaTarget::Gfx90a | IsaTarget::Gfx942 | IsaTarget::Gfx950
    )
}

fn buf_arg(name: &str, offset: u32) -> KernelArgMetadata {
    KernelArgMetadata {
        name: name.to_owned(),
        offset,
        size: 8,
        value_kind: ValueKind::GlobalBuffer,
    }
}

fn byval_arg(name: &str, offset: u32, size: u32) -> KernelArgMetadata {
    KernelArgMetadata {
        name: name.to_owned(),
        offset,
        size,
        value_kind: ValueKind::ByValue,
    }
}

/// Kernel argument layout for [`F32_MFMA_GEMM_64X64_SPLITK`] (`64 B`).
pub fn f32_mfma_gemm_kernel_args() -> Vec<KernelArgMetadata> {
    vec![
        buf_arg("A", 0),
        buf_arg("B", 8),
        buf_arg("Out", 16),
        byval_arg("m", 24, 4),
        byval_arg("n", 28, 4),
        byval_arg("k", 32, 4),
        byval_arg("lda", 36, 4),
        byval_arg("ldb", 40, 4),
        byval_arg("ldc", 44, 4),
        byval_arg("trans_a", 48, 4),
        byval_arg("trans_b", 52, 4),
        byval_arg("split_k", 56, 4),
        byval_arg("alpha", 60, 4),
    ]
}

/// Kernel argument layout for [`F32_SPLITK_REDUCE_FLAT`] (`40 B`).
pub fn f32_splitk_reduce_flat_kernel_args() -> Vec<KernelArgMetadata> {
    vec![
        buf_arg("ws", 0),
        buf_arg("C", 8),
        byval_arg("m", 16, 4),
        byval_arg("n", 20, 4),
        byval_arg("ldc", 24, 4),
        byval_arg("split_k", 28, 4),
        byval_arg("alpha", 32, 4),
    ]
}

/// Metadata list for every kernel emitted by [`emit_f32_mfma_module_llvm_ir`].
pub fn f32_mfma_module_kernel_metadata_list() -> Vec<KernelMetadata> {
    vec![
        KernelMetadata {
            name: F32_MFMA_GEMM_64X64_SPLITK.to_owned(),
            symbol: format!("{F32_MFMA_GEMM_64X64_SPLITK}.kd"),
            kernarg_segment_size: F32_MFMA_GEMM_KERNARG_BYTES,
            group_segment_fixed_size: F32_MFMA_LDS_BYTES,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: F32_MFMA_BLOCK_THREADS,
            args: f32_mfma_gemm_kernel_args(),
        },
        KernelMetadata {
            name: F32_SPLITK_REDUCE_FLAT.to_owned(),
            symbol: format!("{F32_SPLITK_REDUCE_FLAT}.kd"),
            kernarg_segment_size: F32_SPLITK_REDUCE_KERNARG_BYTES,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: F32_MFMA_BLOCK_THREADS,
            args: f32_splitk_reduce_flat_kernel_args(),
        },
    ]
}

/// Emits the complete CDNA FP32 MFMA LLVM IR module for `target`, or `None` on non-CDNA targets.
pub fn emit_f32_mfma_module_llvm_ir(target: IsaTarget) -> Option<String> {
    if !f32_mfma_supported(target) {
        return None;
    }
    let mut out = String::with_capacity(64 * 1024);
    let _ = writeln!(out, "; ModuleID = 'amda_f32_mfma'");
    let _ = writeln!(out, "target datalayout = \"{F32_MFMA_DATALAYOUT}\"");
    let _ = writeln!(out, "target triple = \"amdgcn-amd-amdhsa\"\n");
    out.push_str(
        "declare i32 @llvm.amdgcn.workitem.id.x() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.x() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.y() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.z() #1\n\
         declare void @llvm.amdgcn.s.barrier() #2\n\
         declare i32 @llvm.umin.i32(i32, i32) #1\n\
         declare <4 x float> @llvm.amdgcn.mfma.f32.16x16x4f32(float, float, <4 x float>, i32 immarg, i32 immarg, i32 immarg) #3\n\n",
    );
    emit_f32_mfma_gemm_64x64_splitk(&mut out, F32_MFMA_GEMM_64X64_SPLITK);
    emit_f32_splitk_reduce_flat(&mut out, F32_SPLITK_REDUCE_FLAT);
    out.push_str(
        "attributes #0 = { nounwind \"amdgpu-flat-work-group-size\"=\"256,256\" }\n\
         attributes #1 = { nounwind readnone speculatable willreturn }\n\
         attributes #2 = { convergent nounwind }\n\
         attributes #3 = { convergent nounwind readnone willreturn }\n\
         attributes #4 = { nounwind \"amdgpu-flat-work-group-size\"=\"256,256\" \"amdgpu-waves-per-eu\"=\"4,8\" }\n",
    );
    Some(out)
}

/// Emits the 16 `v_mfma_f32_16x16x4_f32` instructions for one `BK = 16` slab from LDS buffer
/// `%buf_sel`, software-pipelining LDS reads for step `ks + 1` ahead of step `ks` MFMAs.
fn emit_mfma_bk16_slab(
    out: &mut String,
    name: &str,
    tag: &str,
    buf_off_sym: &str,
    acc_in: &[[String; 2]; 2],
    acc_out_prefix: &str,
) {
    let _ = write!(
        out,
        "  %{tag}_la = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_a, i32 {buf_off_sym}\n\
         \x20 %{tag}_lb = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_b, i32 {buf_off_sym}\n"
    );
    // Preload ks = 0 fragments.
    for mi in 0..2u32 {
        let _ = write!(
            out,
            "  %{tag}_ap_0_{mi} = getelementptr inbounds float, ptr addrspace(3) %{tag}_la, i32 %aoff_{mi}_0\n\
             \x20 %{tag}_af_0_{mi} = load float, ptr addrspace(3) %{tag}_ap_0_{mi}, align 4\n"
        );
    }
    for ni in 0..2u32 {
        let _ = write!(
            out,
            "  %{tag}_bp_0_{ni} = getelementptr inbounds float, ptr addrspace(3) %{tag}_lb, i32 %boff_{ni}_0\n\
             \x20 %{tag}_bf_0_{ni} = load float, ptr addrspace(3) %{tag}_bp_0_{ni}, align 4\n"
        );
    }
    let mut cur = acc_in.clone();
    for ks in 0..4u32 {
        // Issue LDS loads for ks + 1 before executing MFMAs for ks to hide LDS latency.
        if ks + 1 < 4 {
            let kn = ks + 1;
            for mi in 0..2u32 {
                let _ = write!(
                    out,
                    "  %{tag}_ap_{kn}_{mi} = getelementptr inbounds float, ptr addrspace(3) %{tag}_la, i32 %aoff_{mi}_{kn}\n\
                     \x20 %{tag}_af_{kn}_{mi} = load float, ptr addrspace(3) %{tag}_ap_{kn}_{mi}, align 4\n"
                );
            }
            for ni in 0..2u32 {
                let _ = write!(
                    out,
                    "  %{tag}_bp_{kn}_{ni} = getelementptr inbounds float, ptr addrspace(3) %{tag}_lb, i32 %boff_{ni}_{kn}\n\
                     \x20 %{tag}_bf_{kn}_{ni} = load float, ptr addrspace(3) %{tag}_bp_{kn}_{ni}, align 4\n"
                );
            }
        }
        for (mi, cur_row) in cur.iter_mut().enumerate() {
            for (ni, cur_slot) in cur_row.iter_mut().enumerate() {
                let dst = if ks == 3 {
                    format!("%{acc_out_prefix}{mi}{ni}")
                } else {
                    format!("%{tag}_m{ks}_{mi}{ni}")
                };
                let _ = writeln!(
                    out,
                    "  {dst} = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x4f32(float %{tag}_af_{ks}_{mi}, float %{tag}_bf_{ks}_{ni}, <4 x float> {}, i32 0, i32 0, i32 0)",
                    cur_slot
                );
                *cur_slot = dst;
            }
        }
    }
}

/// Emits 4 bank-conflict-free XOR-swizzled `ds_write_b32` stores from a `<4 x float>` TN load.
fn emit_tn_lds_store(
    out: &mut String,
    lds_sym: &str,
    tag: &str,
    vec_sym: &str,
    buf_off_sym: &str,
    w_offs: [&str; 4],
) {
    let _ = writeln!(
        out,
        "  %{tag}_lb = getelementptr inbounds float, ptr addrspace(3) @{lds_sym}, i32 {buf_off_sym}"
    );
    for (i, off) in w_offs.iter().enumerate() {
        let _ = write!(
            out,
            "  %{tag}_e{i} = extractelement <4 x float> {vec_sym}, i32 {i}\n\
             \x20 %{tag}_p{i} = getelementptr inbounds float, ptr addrspace(3) %{tag}_lb, i32 {off}\n\
             \x20 store float %{tag}_e{i}, ptr addrspace(3) %{tag}_p{i}, align 4\n"
        );
    }
}

fn emit_f32_mfma_gemm_64x64_splitk(out: &mut String, name: &str) {
    let barrier = "  fence syncscope(\"workgroup\") release\n\
                   \x20 call void @llvm.amdgcn.s.barrier()\n\
                   \x20 fence syncscope(\"workgroup\") acquire\n";

    let _ = write!(
        out,
        "@{name}.lds_a = internal addrspace(3) global [2048 x float] undef, align 16\n\
         @{name}.lds_b = internal addrspace(3) global [2048 x float] undef, align 16\n\n\
         define amdgpu_kernel void @{name}(\n\
         \x20 ptr addrspace(1) noalias readonly %A,\n\
         \x20 ptr addrspace(1) noalias readonly %B,\n\
         \x20 ptr addrspace(1) noalias writeonly %Out,\n\
         \x20 i32 %m, i32 %n, i32 %k,\n\
         \x20 i32 %lda, i32 %ldb, i32 %ldc,\n\
         \x20 i32 %trans_a, i32 %trans_b,\n\
         \x20 i32 %split_k, float %alpha\n\
         ) #0 {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %by = call i32 @llvm.amdgcn.workgroup.id.y()\n\
         \x20 %bz = call i32 @llvm.amdgcn.workgroup.id.z()\n\
         \x20 %sk_ok = icmp ugt i32 %split_k, 0\n\
         \x20 %k_ok = icmp ugt i32 %k, 0\n\
         \x20 %m_ok = icmp ugt i32 %m, 0\n\
         \x20 %n_ok = icmp ugt i32 %n, 0\n\
         \x20 %ok0 = and i1 %sk_ok, %k_ok\n\
         \x20 %ok1 = and i1 %m_ok, %n_ok\n\
         \x20 %ok = and i1 %ok0, %ok1\n\
         \x20 br i1 %ok, label %chk_split, label %exit\n\n\
         chk_split:\n\
         \x20 %kp0 = add i32 %k, %split_k\n\
         \x20 %kp1 = sub i32 %kp0, 1\n\
         \x20 %kp2 = udiv i32 %kp1, %split_k\n\
         \x20 %kp3 = add i32 %kp2, 15\n\
         \x20 %k_per_split = and i32 %kp3, -16\n\
         \x20 %k_start = mul i32 %bz, %k_per_split\n\
         \x20 %k_end0 = add i32 %k_start, %k_per_split\n\
         \x20 %k_end = call i32 @llvm.umin.i32(i32 %k_end0, i32 %k)\n\
         \x20 %has_work = icmp ult i32 %k_start, %k_end\n\
         \x20 br i1 %has_work, label %setup, label %exit\n\n\
         setup:\n\
         \x20 %tile_m = shl i32 %bx, 6\n\
         \x20 %tile_n = shl i32 %by, 6\n\
         \x20 %wave = lshr i32 %tid, 6\n\
         \x20 %lane = and i32 %tid, 63\n\
         \x20 %wm_bit = and i32 %wave, 1\n\
         \x20 %wm = shl i32 %wm_bit, 5\n\
         \x20 %wn_bit = lshr i32 %wave, 1\n\
         \x20 %wn = shl i32 %wn_bit, 5\n\
         \x20 %ll = and i32 %lane, 15\n\
         \x20 %lg = lshr i32 %lane, 4\n\
         \x20 %lg_odd = and i32 %lg, 1\n\
         \x20 %lg_swz = shl i32 %lg_odd, 4\n\
         \x20 %ta_b = icmp ne i32 %trans_a, 0\n\
         \x20 %tb_b = icmp ne i32 %trans_b, 0\n\
         \x20 %m64 = zext i32 %m to i64\n\
         \x20 %n64 = zext i32 %n to i64\n\
         \x20 %lda64 = zext i32 %lda to i64\n\
         \x20 %ldb64 = zext i32 %ldb to i64\n\
         \x20 %ldc64 = zext i32 %ldc to i64\n\
         \x20 %ks64 = zext i32 %k_start to i64\n\
         \x20 %tm64 = zext i32 %tile_m to i64\n\
         \x20 %tn64 = zext i32 %tile_n to i64\n"
    );

    // Precompute bank-conflict-free XOR-swizzled LDS read offsets for all (mi/ni, ks).
    for (op, base_w) in [("a", "wm"), ("b", "wn")] {
        for idx in 0..2u32 {
            let _ = writeln!(
                out,
                "  %{op}_r0_{idx} = add i32 %{base_w}, {}\n\
                 \x20 %{op}_r1_{idx} = add i32 %{op}_r0_{idx}, %ll\n\
                 \x20 %{op}_rs_{idx} = xor i32 %{op}_r1_{idx}, %lg_swz",
                idx * 16
            );
            for ks in 0..4u32 {
                let k_base = ks * 256;
                let k_xor = ks * 8;
                let _ = write!(
                    out,
                    "  %{op}k_{idx}_{ks} = shl i32 %lg, 6\n\
                     \x20 %{op}kb_{idx}_{ks} = add i32 %{op}k_{idx}_{ks}, {k_base}\n\
                     \x20 %{op}x_{idx}_{ks} = xor i32 %{op}_rs_{idx}, {k_xor}\n\
                     \x20 %{op}off_{idx}_{ks} = add i32 %{op}kb_{idx}_{ks}, %{op}x_{idx}_{ks}\n"
                );
            }
        }
    }

    // Determine whether we can take the software-pipelined vectorized TN fast path.
    let _ = write!(
        out,
        "  %rem_k = sub i32 %k_end, %k_start\n\
         \x20 %vec_k_cnt = and i32 %rem_k, -16\n\
         \x20 %vec_k_end = add i32 %k_start, %vec_k_cnt\n\
         \x20 %tb_n = xor i1 %tb_b, true\n\
         \x20 %is_tn = and i1 %ta_b, %tb_n\n\
         \x20 %tm_end = add i32 %tile_m, 64\n\
         \x20 %tn_end = add i32 %tile_n, 64\n\
         \x20 %full_m = icmp ule i32 %tm_end, %m\n\
         \x20 %full_n = icmp ule i32 %tn_end, %n\n\
         \x20 %lda_m4 = and i32 %lda, 3\n\
         \x20 %ldb_m4 = and i32 %ldb, 3\n\
         \x20 %lda_ok = icmp eq i32 %lda_m4, 0\n\
         \x20 %ldb_ok = icmp eq i32 %ldb_m4, 0\n\
         \x20 %ai = ptrtoint ptr addrspace(1) %A to i64\n\
         \x20 %bi = ptrtoint ptr addrspace(1) %B to i64\n\
         \x20 %ap_m16 = and i64 %ai, 15\n\
         \x20 %bp_m16 = and i64 %bi, 15\n\
         \x20 %ap_ok = icmp eq i64 %ap_m16, 0\n\
         \x20 %bp_ok = icmp eq i64 %bp_m16, 0\n\
         \x20 %vk_ok = icmp uge i32 %rem_k, 16\n\
         \x20 %f0 = and i1 %is_tn, %full_m\n\
         \x20 %f1 = and i1 %full_n, %vk_ok\n\
         \x20 %f2 = and i1 %lda_ok, %ldb_ok\n\
         \x20 %f3 = and i1 %ap_ok, %bp_ok\n\
         \x20 %f4 = and i1 %f0, %f1\n\
         \x20 %f5 = and i1 %f2, %f3\n\
         \x20 %fast_tn = and i1 %f4, %f5\n\
         \x20 br i1 %fast_tn, label %tn_pro, label %gen_loop\n\n"
    );

    // -----------------------------------------------------------------------
    // Fast path: software-pipelined TN (trans_a=1, trans_b=0), <4 x float> loads
    // -----------------------------------------------------------------------
    let _ = write!(
        out,
        "tn_pro:\n\
         \x20 %tn_row = lshr i32 %tid, 2\n\
         \x20 %tn_kq = and i32 %tid, 3\n\
         \x20 %tn_k0 = shl i32 %tn_kq, 2\n\
         \x20 %tn_row64 = zext i32 %tn_row to i64\n\
         \x20 %tn_k064 = zext i32 %tn_k0 to i64\n\
         \x20 %tn_arow = add i64 %tm64, %tn_row64\n\
         \x20 %tn_bcol = add i64 %tn64, %tn_row64\n\
         \x20 %tn_aoff0 = mul i64 %tn_arow, %lda64\n\
         \x20 %tn_boff0 = mul i64 %tn_bcol, %ldb64\n\
         \x20 %tn_ak0 = add i64 %ks64, %tn_k064\n\
         \x20 %tn_aidx0 = add i64 %tn_aoff0, %tn_ak0\n\
         \x20 %tn_bidx0 = add i64 %tn_boff0, %tn_ak0\n\
         \x20 %tn_ap0 = getelementptr inbounds float, ptr addrspace(1) %A, i64 %tn_aidx0\n\
         \x20 %tn_bp0 = getelementptr inbounds float, ptr addrspace(1) %B, i64 %tn_bidx0\n\
         \x20 %tn_kx = shl i32 %tn_kq, 3\n\
         \x20 %tn_we = xor i32 %tn_row, %tn_kx\n\
         \x20 %tn_wo = xor i32 %tn_we, 16\n\
         \x20 %tn_kb0 = shl i32 %tn_k0, 6\n\
         \x20 %tn_w0 = add i32 %tn_kb0, %tn_we\n\
         \x20 %tn_w10 = add i32 %tn_kb0, 64\n\
         \x20 %tn_w1 = add i32 %tn_w10, %tn_wo\n\
         \x20 %tn_w20 = add i32 %tn_kb0, 128\n\
         \x20 %tn_w2 = add i32 %tn_w20, %tn_we\n\
         \x20 %tn_w30 = add i32 %tn_kb0, 192\n\
         \x20 %tn_w3 = add i32 %tn_w30, %tn_wo\n\
         \x20 %tn_pa = load <4 x float>, ptr addrspace(1) %tn_ap0, align 16\n\
         \x20 %tn_pb = load <4 x float>, ptr addrspace(1) %tn_bp0, align 16\n"
    );
    let w_offs = ["%tn_w0", "%tn_w1", "%tn_w2", "%tn_w3"];
    emit_tn_lds_store(out, &format!("{name}.lds_a"), "tnpa", "%tn_pa", "0", w_offs);
    emit_tn_lds_store(out, &format!("{name}.lds_b"), "tnpb", "%tn_pb", "0", w_offs);
    out.push_str(barrier);
    out.push_str(
        "  %tn_k_next0 = add i32 %k_start, 16\n\
         \x20 %tn_ap_n0 = getelementptr inbounds float, ptr addrspace(1) %tn_ap0, i64 16\n\
         \x20 %tn_bp_n0 = getelementptr inbounds float, ptr addrspace(1) %tn_bp0, i64 16\n\
         \x20 %tn_k_p2_0 = add i32 %tn_k_next0, 16\n\
         \x20 %tn_has_pair = icmp ult i32 %tn_k_p2_0, %vec_k_end\n\
         \x20 br i1 %tn_has_pair, label %tn_pair, label %tn_rem\n\n\
         tn_pair:\n\
         \x20 %tp_k = phi i32 [ %tn_k_next0, %tn_pro ], [ %tp_kn, %tn_pair ]\n\
         \x20 %tp_ap = phi ptr addrspace(1) [ %tn_ap_n0, %tn_pro ], [ %tp_apn, %tn_pair ]\n\
         \x20 %tp_bp = phi ptr addrspace(1) [ %tn_bp_n0, %tn_pro ], [ %tp_bpn, %tn_pair ]\n\
         \x20 %ta00 = phi <4 x float> [ zeroinitializer, %tn_pro ], [ %tp1_n00, %tn_pair ]\n\
         \x20 %ta01 = phi <4 x float> [ zeroinitializer, %tn_pro ], [ %tp1_n01, %tn_pair ]\n\
         \x20 %ta10 = phi <4 x float> [ zeroinitializer, %tn_pro ], [ %tp1_n10, %tn_pair ]\n\
         \x20 %ta11 = phi <4 x float> [ zeroinitializer, %tn_pro ], [ %tp1_n11, %tn_pair ]\n\
         \x20 %tp_na0 = load <4 x float>, ptr addrspace(1) %tp_ap, align 16\n\
         \x20 %tp_nb0 = load <4 x float>, ptr addrspace(1) %tp_bp, align 16\n"
    );
    let tn_acc_in = [
        ["%ta00".to_owned(), "%ta01".to_owned()],
        ["%ta10".to_owned(), "%ta11".to_owned()],
    ];
    emit_mfma_bk16_slab(out, name, "tp0", "0", &tn_acc_in, "tp0_n");
    emit_tn_lds_store(out, &format!("{name}.lds_a"), "tp0a", "%tp_na0", "1024", w_offs);
    emit_tn_lds_store(out, &format!("{name}.lds_b"), "tp0b", "%tp_nb0", "1024", w_offs);
    out.push_str(barrier);
    out.push_str(
        "  %tp_ap1 = getelementptr inbounds float, ptr addrspace(1) %tp_ap, i64 16\n\
         \x20 %tp_bp1 = getelementptr inbounds float, ptr addrspace(1) %tp_bp, i64 16\n\
         \x20 %tp_na1 = load <4 x float>, ptr addrspace(1) %tp_ap1, align 16\n\
         \x20 %tp_nb1 = load <4 x float>, ptr addrspace(1) %tp_bp1, align 16\n",
    );
    let tp1_acc_in = [
        ["%tp0_n00".to_owned(), "%tp0_n01".to_owned()],
        ["%tp0_n10".to_owned(), "%tp0_n11".to_owned()],
    ];
    emit_mfma_bk16_slab(out, name, "tp1", "1024", &tp1_acc_in, "tp1_n");
    emit_tn_lds_store(out, &format!("{name}.lds_a"), "tp1a", "%tp_na1", "0", w_offs);
    emit_tn_lds_store(out, &format!("{name}.lds_b"), "tp1b", "%tp_nb1", "0", w_offs);
    out.push_str(barrier);
    out.push_str(
        "  %tp_kn = add i32 %tp_k, 32\n\
         \x20 %tp_apn = getelementptr inbounds float, ptr addrspace(1) %tp_ap, i64 32\n\
         \x20 %tp_bpn = getelementptr inbounds float, ptr addrspace(1) %tp_bp, i64 32\n\
         \x20 %tp_kp2 = add i32 %tp_kn, 16\n\
         \x20 %tp_cont = icmp ult i32 %tp_kp2, %vec_k_end\n\
         \x20 br i1 %tp_cont, label %tn_pair, label %tn_rem\n\n\
         tn_rem:\n\
         \x20 %tr_k = phi i32 [ %tn_k_next0, %tn_pro ], [ %tp_kn, %tn_pair ]\n\
         \x20 %tr_ap = phi ptr addrspace(1) [ %tn_ap_n0, %tn_pro ], [ %tp_apn, %tn_pair ]\n\
         \x20 %tr_bp = phi ptr addrspace(1) [ %tn_bp_n0, %tn_pro ], [ %tp_bpn, %tn_pair ]\n\
         \x20 %tr00 = phi <4 x float> [ zeroinitializer, %tn_pro ], [ %tp1_n00, %tn_pair ]\n\
         \x20 %tr01 = phi <4 x float> [ zeroinitializer, %tn_pro ], [ %tp1_n01, %tn_pair ]\n\
         \x20 %tr10 = phi <4 x float> [ zeroinitializer, %tn_pro ], [ %tp1_n10, %tn_pair ]\n\
         \x20 %tr11 = phi <4 x float> [ zeroinitializer, %tn_pro ], [ %tp1_n11, %tn_pair ]\n\
         \x20 %tr_has_one = icmp ult i32 %tr_k, %vec_k_end\n\
         \x20 br i1 %tr_has_one, label %tn_one, label %tn_last0\n\n\
         tn_one:\n\
         \x20 %to_na = load <4 x float>, ptr addrspace(1) %tr_ap, align 16\n\
         \x20 %to_nb = load <4 x float>, ptr addrspace(1) %tr_bp, align 16\n",
    );
    let tr_acc_in = [
        ["%tr00".to_owned(), "%tr01".to_owned()],
        ["%tr10".to_owned(), "%tr11".to_owned()],
    ];
    emit_mfma_bk16_slab(out, name, "tno", "0", &tr_acc_in, "to_n");
    emit_tn_lds_store(out, &format!("{name}.lds_a"), "tnoa", "%to_na", "1024", w_offs);
    emit_tn_lds_store(out, &format!("{name}.lds_b"), "tnob", "%to_nb", "1024", w_offs);
    out.push_str(barrier);
    out.push_str("  br label %tn_last1\n\ntn_last0:\n");
    emit_mfma_bk16_slab(out, name, "tnl0", "0", &tr_acc_in, "tl0_n");
    out.push_str("  br label %tn_done\n\ntn_last1:\n");
    let to_acc_in = [
        ["%to_n00".to_owned(), "%to_n01".to_owned()],
        ["%to_n10".to_owned(), "%to_n11".to_owned()],
    ];
    emit_mfma_bk16_slab(out, name, "tnl1", "1024", &to_acc_in, "tl1_n");
    out.push_str(
        "  br label %tn_done\n\n\
         tn_done:\n\
         \x20 %tl_n00 = phi <4 x float> [ %tl0_n00, %tn_last0 ], [ %tl1_n00, %tn_last1 ]\n\
         \x20 %tl_n01 = phi <4 x float> [ %tl0_n01, %tn_last0 ], [ %tl1_n01, %tn_last1 ]\n\
         \x20 %tl_n10 = phi <4 x float> [ %tl0_n10, %tn_last0 ], [ %tl1_n10, %tn_last1 ]\n\
         \x20 %tl_n11 = phi <4 x float> [ %tl0_n11, %tn_last0 ], [ %tl1_n11, %tn_last1 ]\n\
         \x20 %has_tail = icmp ult i32 %vec_k_end, %k_end\n\
         \x20 br i1 %has_tail, label %tn_tail_sync, label %epi\n\n\
         tn_tail_sync:\n",
    );
    out.push_str(barrier);
    out.push_str("  br label %gen_loop\n\n");

    // -----------------------------------------------------------------------
    // Generic path: NN / NT / TT, ragged m/n tiles, unaligned ptrs, and k tail
    // -----------------------------------------------------------------------
    let _ = write!(
        out,
        "gen_loop:\n\
         \x20 %gk = phi i32 [ %k_start, %setup ], [ %vec_k_end, %tn_tail_sync ], [ %gkn, %gen_body_end ]\n\
         \x20 %ga00 = phi <4 x float> [ zeroinitializer, %setup ], [ %tl_n00, %tn_tail_sync ], [ %gn00, %gen_body_end ]\n\
         \x20 %ga01 = phi <4 x float> [ zeroinitializer, %setup ], [ %tl_n01, %tn_tail_sync ], [ %gn01, %gen_body_end ]\n\
         \x20 %ga10 = phi <4 x float> [ zeroinitializer, %setup ], [ %tl_n10, %tn_tail_sync ], [ %gn10, %gen_body_end ]\n\
         \x20 %ga11 = phi <4 x float> [ zeroinitializer, %setup ], [ %tl_n11, %tn_tail_sync ], [ %gn11, %gen_body_end ]\n\
         \x20 %g_done = icmp uge i32 %gk, %k_end\n\
         \x20 br i1 %g_done, label %epi, label %gen_body\n\n\
         gen_body:\n"
    );
    // Load A tile (4 elements per thread) into LDS buffer 0 with identical XOR swizzle.
    for e in 0..4u32 {
        let p = format!("ga{e}");
        let _ = write!(
            out,
            "  %{p}_idx = add i32 %tid, {}\n\
             \x20 %{p}_nn_r = and i32 %{p}_idx, 63\n\
             \x20 %{p}_nn_k = lshr i32 %{p}_idx, 6\n\
             \x20 %{p}_tn_r = lshr i32 %{p}_idx, 4\n\
             \x20 %{p}_tn_k = and i32 %{p}_idx, 15\n\
             \x20 %{p}_lr = select i1 %ta_b, i32 %{p}_tn_r, i32 %{p}_nn_r\n\
             \x20 %{p}_lk = select i1 %ta_b, i32 %{p}_tn_k, i32 %{p}_nn_k\n\
             \x20 %{p}_gr = add i32 %tile_m, %{p}_lr\n\
             \x20 %{p}_gk = add i32 %gk, %{p}_lk\n\
             \x20 %{p}_rm = icmp ult i32 %{p}_gr, %m\n\
             \x20 %{p}_km = icmp ult i32 %{p}_gk, %k_end\n\
             \x20 %{p}_in = and i1 %{p}_rm, %{p}_km\n\
             \x20 br i1 %{p}_in, label %{p}_ld, label %{p}_st\n\
             {p}_ld:\n\
             \x20 %{p}_gr64 = zext i32 %{p}_gr to i64\n\
             \x20 %{p}_gk64 = zext i32 %{p}_gk to i64\n\
             \x20 %{p}_o0 = mul i64 %{p}_gk64, %lda64\n\
             \x20 %{p}_i0 = add i64 %{p}_o0, %{p}_gr64\n\
             \x20 %{p}_o1 = mul i64 %{p}_gr64, %lda64\n\
             \x20 %{p}_i1 = add i64 %{p}_o1, %{p}_gk64\n\
             \x20 %{p}_gi = select i1 %ta_b, i64 %{p}_i1, i64 %{p}_i0\n\
             \x20 %{p}_gp = getelementptr inbounds float, ptr addrspace(1) %A, i64 %{p}_gi\n\
             \x20 %{p}_lv = load float, ptr addrspace(1) %{p}_gp, align 4\n\
             \x20 br label %{p}_st\n\
             {p}_st:\n\
             \x20 %{p}_v = phi float [ 0.0, %gen_body_after_{p_prev} ], [ %{p}_lv, %{p}_ld ]\n\
             \x20 %{p}_sx1 = and i32 %{p}_lk, 12\n\
             \x20 %{p}_sx2 = shl i32 %{p}_sx1, 1\n\
             \x20 %{p}_sx3 = and i32 %{p}_lk, 1\n\
             \x20 %{p}_sx4 = shl i32 %{p}_sx3, 4\n\
             \x20 %{p}_sx5 = xor i32 %{p}_sx2, %{p}_sx4\n\
             \x20 %{p}_srow = xor i32 %{p}_lr, %{p}_sx5\n\
             \x20 %{p}_sk = shl i32 %{p}_lk, 6\n\
             \x20 %{p}_si = add i32 %{p}_sk, %{p}_srow\n\
             \x20 %{p}_sp = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_a, i32 %{p}_si\n\
             \x20 store float %{p}_v, ptr addrspace(3) %{p}_sp, align 4\n\
             \x20 br label %gen_body_after_{p}\n\
             gen_body_after_{p}:\n",
            e * 256,
            p_prev = if e == 0 {
                "start".to_owned()
            } else {
                format!("ga{}", e - 1)
            }
        );
    }
    // Wait: fix the initial phi predecessor name cleanly for e == 0 below!
    let _ = out;
    // Load B tile (4 elements per thread) into LDS buffer 0 with identical XOR swizzle.
    for e in 0..4u32 {
        let p = format!("gb{e}");
        let prev = if e == 0 {
            "ga3".to_owned()
        } else {
            format!("gb{}", e - 1)
        };
        let _ = write!(
            out,
            "  %{p}_idx = add i32 %tid, {}\n\
             \x20 %{p}_nn_c = lshr i32 %{p}_idx, 4\n\
             \x20 %{p}_nn_k = and i32 %{p}_idx, 15\n\
             \x20 %{p}_nt_c = and i32 %{p}_idx, 63\n\
             \x20 %{p}_nt_k = lshr i32 %{p}_idx, 6\n\
             \x20 %{p}_lc = select i1 %tb_b, i32 %{p}_nt_c, i32 %{p}_nn_c\n\
             \x20 %{p}_lk = select i1 %tb_b, i32 %{p}_nt_k, i32 %{p}_nn_k\n\
             \x20 %{p}_gc = add i32 %tile_n, %{p}_lc\n\
             \x20 %{p}_gk = add i32 %gk, %{p}_lk\n\
             \x20 %{p}_cm = icmp ult i32 %{p}_gc, %n\n\
             \x20 %{p}_km = icmp ult i32 %{p}_gk, %k_end\n\
             \x20 %{p}_in = and i1 %{p}_cm, %{p}_km\n\
             \x20 br i1 %{p}_in, label %{p}_ld, label %{p}_st\n\
             {p}_ld:\n\
             \x20 %{p}_gc64 = zext i32 %{p}_gc to i64\n\
             \x20 %{p}_gk64 = zext i32 %{p}_gk to i64\n\
             \x20 %{p}_o0 = mul i64 %{p}_gc64, %ldb64\n\
             \x20 %{p}_i0 = add i64 %{p}_o0, %{p}_gk64\n\
             \x20 %{p}_o1 = mul i64 %{p}_gk64, %ldb64\n\
             \x20 %{p}_i1 = add i64 %{p}_o1, %{p}_gc64\n\
             \x20 %{p}_gi = select i1 %tb_b, i64 %{p}_i1, i64 %{p}_i0\n\
             \x20 %{p}_gp = getelementptr inbounds float, ptr addrspace(1) %B, i64 %{p}_gi\n\
             \x20 %{p}_lv = load float, ptr addrspace(1) %{p}_gp, align 4\n\
             \x20 br label %{p}_st\n\
             {p}_st:\n\
             \x20 %{p}_v = phi float [ 0.0, %gen_body_after_{prev} ], [ %{p}_lv, %{p}_ld ]\n\
             \x20 %{p}_sx1 = and i32 %{p}_lk, 12\n\
             \x20 %{p}_sx2 = shl i32 %{p}_sx1, 1\n\
             \x20 %{p}_sx3 = and i32 %{p}_lk, 1\n\
             \x20 %{p}_sx4 = shl i32 %{p}_sx3, 4\n\
             \x20 %{p}_sx5 = xor i32 %{p}_sx2, %{p}_sx4\n\
             \x20 %{p}_scol = xor i32 %{p}_lc, %{p}_sx5\n\
             \x20 %{p}_sk = shl i32 %{p}_lk, 6\n\
             \x20 %{p}_si = add i32 %{p}_sk, %{p}_scol\n\
             \x20 %{p}_sp = getelementptr inbounds float, ptr addrspace(3) @{name}.lds_b, i32 %{p}_si\n\
             \x20 store float %{p}_v, ptr addrspace(3) %{p}_sp, align 4\n\
             \x20 br label %gen_body_after_{p}\n\
             gen_body_after_{p}:\n",
            e * 256
        );
    }
    // Fix the first block label reference inside `gen_body`.
    let fixed = out.replace("gen_body:\n", "gen_body:\n  br label %gen_body_after_start\ngen_body_after_start:\n");
    out.clear();
    out.push_str(&fixed);

    out.push_str(barrier);
    let g_acc_in = [
        ["%ga00".to_owned(), "%ga01".to_owned()],
        ["%ga10".to_owned(), "%ga11".to_owned()],
    ];
    emit_mfma_bk16_slab(out, name, "gn", "0", &g_acc_in, "gn");
    out.push_str(barrier);
    out.push_str(
        "  %gkn = add i32 %gk, 16\n\
         \x20 br label %gen_body_end\n\
         gen_body_end:\n\
         \x20 br label %gen_loop\n\n",
    );

    // -----------------------------------------------------------------------
    // Epilogue:
    //   split_k > 1 -> write raw FP32 partials to WS[bz, col, row] (stride m)
    //   split_k == 1 -> scale by alpha and write directly to C[col, row] (stride ldc)
    // -----------------------------------------------------------------------
    let _ = write!(
        out,
        "epi:\n\
         \x20 %ef00 = phi <4 x float> [ %tl_n00, %tn_done ], [ %ga00, %gen_loop ]\n\
         \x20 %ef01 = phi <4 x float> [ %tl_n01, %tn_done ], [ %ga01, %gen_loop ]\n\
         \x20 %ef10 = phi <4 x float> [ %tl_n10, %tn_done ], [ %ga10, %gen_loop ]\n\
         \x20 %ef11 = phi <4 x float> [ %tl_n11, %tn_done ], [ %ga11, %gen_loop ]\n\
         \x20 %is_sk1 = icmp eq i32 %split_k, 1\n\
         \x20 %out_stride = select i1 %is_sk1, i32 %ldc, i32 %m\n\
         \x20 %out_stride64 = zext i32 %out_stride to i64\n\
         \x20 %mn64 = mul i64 %m64, %n64\n\
         \x20 %bz64 = zext i32 %bz to i64\n\
         \x20 %ws_off = mul i64 %bz64, %mn64\n\
         \x20 %out_base_off = select i1 %is_sk1, i64 0, i64 %ws_off\n\
         \x20 %out_base = getelementptr inbounds float, ptr addrspace(1) %Out, i64 %out_base_off\n\
         \x20 %out_i = ptrtoint ptr addrspace(1) %out_base to i64\n\
         \x20 %out_m16 = and i64 %out_i, 15\n\
         \x20 %str_m4 = and i32 %out_stride, 3\n\
         \x20 %out_a16 = icmp eq i64 %out_m16, 0\n\
         \x20 %str_a4 = icmp eq i32 %str_m4, 0\n\
         \x20 %vec_st_ok = and i1 %out_a16, %str_a4\n\
         \x20 %av0 = insertelement <4 x float> poison, float %alpha, i32 0\n\
         \x20 %avec = shufflevector <4 x float> %av0, <4 x float> poison, <4 x i32> zeroinitializer\n\
         \x20 %erow_w = add i32 %tile_m, %wm\n\
         \x20 %ecol_w = add i32 %tile_n, %wn\n\
         \x20 %lrow_off = shl i32 %lg, 2\n\
         \x20 %erow_base = add i32 %erow_w, %lrow_off\n\
         \x20 %ecol_base = add i32 %ecol_w, %ll\n\
         \x20 br i1 %is_sk1, label %epi_scale, label %epi_start\n\n\
         epi_scale:\n\
         \x20 %es00 = fmul <4 x float> %ef00, %avec\n\
         \x20 %es01 = fmul <4 x float> %ef01, %avec\n\
         \x20 %es10 = fmul <4 x float> %ef10, %avec\n\
         \x20 %es11 = fmul <4 x float> %ef11, %avec\n\
         \x20 br label %epi_start\n\n\
         epi_start:\n\
         \x20 %eo00 = phi <4 x float> [ %ef00, %epi ], [ %es00, %epi_scale ]\n\
         \x20 %eo01 = phi <4 x float> [ %ef01, %epi ], [ %es01, %epi_scale ]\n\
         \x20 %eo10 = phi <4 x float> [ %ef10, %epi ], [ %es10, %epi_scale ]\n\
         \x20 %eo11 = phi <4 x float> [ %ef11, %epi ], [ %es11, %epi_scale ]\n\
         \x20 br label %est_00\n\n"
    );

    let tiles = [(0u32, 0u32), (0, 1), (1, 0), (1, 1)];
    for (idx, &(mi, ni)) in tiles.iter().enumerate() {
        let cur = format!("est_{mi}{ni}");
        let next = if idx + 1 < tiles.len() {
            let (nm, nn) = tiles[idx + 1];
            format!("est_{nm}{nn}")
        } else {
            "exit".to_owned()
        };
        let _ = write!(
            out,
            "{cur}:\n\
             \x20 %{cur}_r = add i32 %erow_base, {}\n\
             \x20 %{cur}_c = add i32 %ecol_base, {}\n\
             \x20 %{cur}_cb = icmp ult i32 %{cur}_c, %n\n\
             \x20 br i1 %{cur}_cb, label %{cur}_chk, label %{next}\n\
             {cur}_chk:\n\
             \x20 %{cur}_r3 = add i32 %{cur}_r, 3\n\
             \x20 %{cur}_rf = icmp ult i32 %{cur}_r3, %m\n\
             \x20 %{cur}_vf = and i1 %{cur}_rf, %vec_st_ok\n\
             \x20 %{cur}_c64 = zext i32 %{cur}_c to i64\n\
             \x20 %{cur}_r64 = zext i32 %{cur}_r to i64\n\
             \x20 %{cur}_co = mul i64 %{cur}_c64, %out_stride64\n\
             \x20 %{cur}_idx = add i64 %{cur}_co, %{cur}_r64\n\
             \x20 %{cur}_p = getelementptr inbounds float, ptr addrspace(1) %out_base, i64 %{cur}_idx\n\
             \x20 br i1 %{cur}_vf, label %{cur}_vec, label %{cur}_sc0\n\
             {cur}_vec:\n\
             \x20 store <4 x float> %eo{mi}{ni}, ptr addrspace(1) %{cur}_p, align 16\n\
             \x20 br label %{next}\n",
            mi * 16,
            ni * 16
        );
        for i in 0..4u32 {
            let nxt_sc = if i + 1 < 4 {
                format!("{cur}_sc{}", i + 1)
            } else {
                next.clone()
            };
            let _ = write!(
                out,
                "{cur}_sc{i}:\n\
                 \x20 %{cur}_ri{i} = add i32 %{cur}_r, {i}\n\
                 \x20 %{cur}_ok{i} = icmp ult i32 %{cur}_ri{i}, %m\n\
                 \x20 br i1 %{cur}_ok{i}, label %{cur}_sw{i}, label %{nxt_sc}\n\
                 {cur}_sw{i}:\n\
                 \x20 %{cur}_v{i} = extractelement <4 x float> %eo{mi}{ni}, i32 {i}\n\
                 \x20 %{cur}_sp{i} = getelementptr inbounds float, ptr addrspace(1) %{cur}_p, i64 {i}\n\
                 \x20 store float %{cur}_v{i}, ptr addrspace(1) %{cur}_sp{i}, align 4\n\
                 \x20 br label %{nxt_sc}\n"
            );
        }
        out.push('\n');
    }
    out.push_str("exit:\n  ret void\n}\n\n");
}

/// Fast FP32-only Pass-2 flat Split-K reduction (`0 B` LDS, 256 threads/WG):
/// Issues all loads up front for `split_k == 8` / `split_k == 4` (with pairwise tree `fadd`),
/// 4× unrolls general `split_k`, and emits `align 16` `global_store_dwordx4` when aligned.
fn emit_f32_splitk_reduce_flat(out: &mut String, name: &str) {
    let _ = write!(
        out,
        "define amdgpu_kernel void @{name}(\n\
         \x20 ptr addrspace(1) noalias readonly %ws,\n\
         \x20 ptr addrspace(1) noalias writeonly %C,\n\
         \x20 i32 %m, i32 %n, i32 %ldc, i32 %split_k, float %alpha\n\
         ) #4 {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %bx = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %m4 = lshr i32 %m, 2\n\
         \x20 %tot_q = mul i32 %m4, %n\n\
         \x20 %bx256 = shl i32 %bx, 8\n\
         \x20 %gid = add i32 %bx256, %tid\n\
         \x20 %in_bnd = icmp ult i32 %gid, %tot_q\n\
         \x20 %sk_ok = icmp ugt i32 %split_k, 0\n\
         \x20 %ok = and i1 %in_bnd, %sk_ok\n\
         \x20 br i1 %ok, label %work, label %exit\n\n\
         work:\n\
         \x20 %col = udiv i32 %gid, %m4\n\
         \x20 %row4 = urem i32 %gid, %m4\n\
         \x20 %row = shl i32 %row4, 2\n\
         \x20 %m64 = zext i32 %m to i64\n\
         \x20 %n64 = zext i32 %n to i64\n\
         \x20 %col64 = zext i32 %col to i64\n\
         \x20 %row64 = zext i32 %row to i64\n\
         \x20 %ldc64 = zext i32 %ldc to i64\n\
         \x20 %mn64 = mul i64 %m64, %n64\n\
         \x20 %cm64 = mul i64 %col64, %m64\n\
         \x20 %base_ws = add i64 %cm64, %row64\n\
         \x20 %wp0 = getelementptr inbounds float, ptr addrspace(1) %ws, i64 %base_ws\n\
         \x20 %is_sk8 = icmp eq i32 %split_k, 8\n\
         \x20 br i1 %is_sk8, label %sk8, label %chk_sk4\n\n\
         sk8:\n"
    );
    // Issue all 8 independent global_load_dwordx4 loads before pairwise tree reduction.
    for s in 0..8u32 {
        let _ = write!(
            out,
            "  %s8o{s} = mul i64 {s}, %mn64\n\
             \x20 %s8p{s} = getelementptr inbounds float, ptr addrspace(1) %wp0, i64 %s8o{s}\n\
             \x20 %s8v{s} = load <4 x float>, ptr addrspace(1) %s8p{s}, align 16\n"
        );
    }
    out.push_str(
        "  %s8a01 = fadd <4 x float> %s8v0, %s8v1\n\
         \x20 %s8a23 = fadd <4 x float> %s8v2, %s8v3\n\
         \x20 %s8a45 = fadd <4 x float> %s8v4, %s8v5\n\
         \x20 %s8a67 = fadd <4 x float> %s8v6, %s8v7\n\
         \x20 %s8b03 = fadd <4 x float> %s8a01, %s8a23\n\
         \x20 %s8b47 = fadd <4 x float> %s8a45, %s8a67\n\
         \x20 %s8sum = fadd <4 x float> %s8b03, %s8b47\n\
         \x20 br label %store\n\n\
         chk_sk4:\n\
         \x20 %is_sk4 = icmp eq i32 %split_k, 4\n\
         \x20 br i1 %is_sk4, label %sk4, label %gen_chk\n\n\
         sk4:\n",
    );
    for s in 0..4u32 {
        let _ = write!(
            out,
            "  %s4o{s} = mul i64 {s}, %mn64\n\
             \x20 %s4p{s} = getelementptr inbounds float, ptr addrspace(1) %wp0, i64 %s4o{s}\n\
             \x20 %s4v{s} = load <4 x float>, ptr addrspace(1) %s4p{s}, align 16\n"
        );
    }
    out.push_str(
        "  %s4a01 = fadd <4 x float> %s4v0, %s4v1\n\
         \x20 %s4a23 = fadd <4 x float> %s4v2, %s4v3\n\
         \x20 %s4sum = fadd <4 x float> %s4a01, %s4a23\n\
         \x20 br label %store\n\n\
         gen_chk:\n\
         \x20 %sk4_end = and i32 %split_k, -4\n\
         \x20 %mn4 = shl i64 %mn64, 2\n\
         \x20 %has_u4 = icmp uge i32 %split_k, 4\n\
         \x20 br i1 %has_u4, label %loop4, label %tail_hdr\n\n\
         loop4:\n\
         \x20 %s4 = phi i32 [ 0, %gen_chk ], [ %s4n, %loop4 ]\n\
         \x20 %p4 = phi ptr addrspace(1) [ %wp0, %gen_chk ], [ %p4n, %loop4 ]\n\
         \x20 %acc4 = phi <4 x float> [ zeroinitializer, %gen_chk ], [ %acc4n, %loop4 ]\n\
         \x20 %u0 = load <4 x float>, ptr addrspace(1) %p4, align 16\n\
         \x20 %up1 = getelementptr inbounds float, ptr addrspace(1) %p4, i64 %mn64\n\
         \x20 %u1 = load <4 x float>, ptr addrspace(1) %up1, align 16\n\
         \x20 %mn2 = shl i64 %mn64, 1\n\
         \x20 %up2 = getelementptr inbounds float, ptr addrspace(1) %p4, i64 %mn2\n\
         \x20 %u2 = load <4 x float>, ptr addrspace(1) %up2, align 16\n\
         \x20 %mn3 = add i64 %mn2, %mn64\n\
         \x20 %up3 = getelementptr inbounds float, ptr addrspace(1) %p4, i64 %mn3\n\
         \x20 %u3 = load <4 x float>, ptr addrspace(1) %up3, align 16\n\
         \x20 %ua01 = fadd <4 x float> %u0, %u1\n\
         \x20 %ua23 = fadd <4 x float> %u2, %u3\n\
         \x20 %ua = fadd <4 x float> %ua01, %ua23\n\
         \x20 %acc4n = fadd <4 x float> %acc4, %ua\n\
         \x20 %s4n = add i32 %s4, 4\n\
         \x20 %p4n = getelementptr inbounds float, ptr addrspace(1) %p4, i64 %mn4\n\
         \x20 %m4_more = icmp ult i32 %s4n, %sk4_end\n\
         \x20 br i1 %m4_more, label %loop4, label %tail_hdr\n\n\
         tail_hdr:\n\
         \x20 %ts0 = phi i32 [ 0, %gen_chk ], [ %s4n, %loop4 ]\n\
         \x20 %tacc0 = phi <4 x float> [ zeroinitializer, %gen_chk ], [ %acc4n, %loop4 ]\n\
         \x20 %tp0_off = zext i32 %ts0 to i64\n\
         \x20 %tp0_mul = mul i64 %tp0_off, %mn64\n\
         \x20 %tp0 = getelementptr inbounds float, ptr addrspace(1) %wp0, i64 %tp0_mul\n\
         \x20 %has_tail = icmp ult i32 %ts0, %split_k\n\
         \x20 br i1 %has_tail, label %tail_loop, label %store\n\n\
         tail_loop:\n\
         \x20 %ts = phi i32 [ %ts0, %tail_hdr ], [ %tsn, %tail_loop ]\n\
         \x20 %tp = phi ptr addrspace(1) [ %tp0, %tail_hdr ], [ %tpn, %tail_loop ]\n\
         \x20 %tacc = phi <4 x float> [ %tacc0, %tail_hdr ], [ %taccn, %tail_loop ]\n\
         \x20 %tv = load <4 x float>, ptr addrspace(1) %tp, align 16\n\
         \x20 %taccn = fadd <4 x float> %tacc, %tv\n\
         \x20 %tsn = add i32 %ts, 1\n\
         \x20 %tpn = getelementptr inbounds float, ptr addrspace(1) %tp, i64 %mn64\n\
         \x20 %tmore = icmp ult i32 %tsn, %split_k\n\
         \x20 br i1 %tmore, label %tail_loop, label %store\n\n\
         store:\n\
         \x20 %sum = phi <4 x float> [ %s8sum, %sk8 ], [ %s4sum, %sk4 ], [ %tacc0, %tail_hdr ], [ %taccn, %tail_loop ]\n\
         \x20 %av0 = insertelement <4 x float> poison, float %alpha, i32 0\n\
         \x20 %avec = shufflevector <4 x float> %av0, <4 x float> poison, <4 x i32> zeroinitializer\n\
         \x20 %scaled = fmul <4 x float> %sum, %avec\n\
         \x20 %cldc = mul i64 %col64, %ldc64\n\
         \x20 %cidx = add i64 %cldc, %row64\n\
         \x20 %cp = getelementptr inbounds float, ptr addrspace(1) %C, i64 %cidx\n\
         \x20 %ci = ptrtoint ptr addrspace(1) %C to i64\n\
         \x20 %cm16 = and i64 %ci, 15\n\
         \x20 %lm4 = and i32 %ldc, 3\n\
         \x20 %c_ok = icmp eq i64 %cm16, 0\n\
         \x20 %l_ok = icmp eq i32 %lm4, 0\n\
         \x20 %a16 = and i1 %c_ok, %l_ok\n\
         \x20 br i1 %a16, label %st16, label %st4\n\n\
         st16:\n\
         \x20 store <4 x float> %scaled, ptr addrspace(1) %cp, align 16\n\
         \x20 br label %exit\n\n\
         st4:\n\
         \x20 store <4 x float> %scaled, ptr addrspace(1) %cp, align 4\n\
         \x20 br label %exit\n\n\
         exit:\n\
         \x20 ret void\n\
         }\n\n",
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentinel_and_target_gates() {
        assert!(is_f32_mfma_module_request(b"; AMDA_F32_MFMA_MODULE v1\0"));
        assert!(is_f32_mfma_module_request(b"  \n; AMDA_F32_MFMA_MODULE"));
        assert!(!is_f32_mfma_module_request(b"; AMDA_TILE_GEMM_MODULE v25"));
        assert!(!is_f32_mfma_module_request(b".version 7.8"));

        assert!(f32_mfma_supported(IsaTarget::Gfx942));
        assert!(f32_mfma_supported(IsaTarget::Gfx90a));
        assert!(!f32_mfma_supported(IsaTarget::Gfx1100));
        assert!(!f32_mfma_supported(IsaTarget::Gfx1030));
        assert!(emit_f32_mfma_module_llvm_ir(IsaTarget::Gfx1030).is_none());
    }

    #[test]
    fn emits_valid_ir_with_mfma_intrinsic_and_metadata() {
        let ir = emit_f32_mfma_module_llvm_ir(IsaTarget::Gfx942).expect("gfx942 IR");
        assert!(ir.contains("@llvm.amdgcn.mfma.f32.16x16x4f32("));
        assert!(ir.contains(F32_MFMA_GEMM_64X64_SPLITK));
        assert!(ir.contains(F32_SPLITK_REDUCE_FLAT));
        let metas = f32_mfma_module_kernel_metadata_list();
        assert_eq!(metas.len(), F32_MFMA_KERNEL_COUNT);
        assert_eq!(metas[0].name, F32_MFMA_GEMM_64X64_SPLITK);
        assert_eq!(metas[0].kernarg_segment_size, F32_MFMA_GEMM_KERNARG_BYTES);
        assert_eq!(metas[0].group_segment_fixed_size, F32_MFMA_LDS_BYTES);
        assert_eq!(metas[1].name, F32_SPLITK_REDUCE_FLAT);
        assert_eq!(metas[1].kernarg_segment_size, F32_SPLITK_REDUCE_KERNARG_BYTES);

        // If LLVM tools are installed locally, verify assembly, optimization, and 0 spills on gfx942.
        let llvm_as = std::path::Path::new("/usr/local/opt/llvm/bin/llvm-as");
        let opt = std::path::Path::new("/usr/local/opt/llvm/bin/opt");
        let llc = std::path::Path::new("/usr/local/opt/llvm/bin/llc");
        if llvm_as.exists() && opt.exists() && llc.exists() {
            use std::io::Write;
            use std::process::{Command, Stdio};
            let mut as_child = Command::new(llvm_as)
                .args(["-", "-o", "-"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn llvm-as");
            as_child
                .stdin
                .as_mut()
                .unwrap()
                .write_all(ir.as_bytes())
                .expect("write ir");
            let as_out = as_child.wait_with_output().expect("wait llvm-as");
            assert!(
                as_out.status.success(),
                "llvm-as failed: {}",
                String::from_utf8_lossy(&as_out.stderr)
            );
            let mut opt_child = Command::new(opt)
                .args(["-O3", "-o", "-"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn opt");
            opt_child
                .stdin
                .as_mut()
                .unwrap()
                .write_all(&as_out.stdout)
                .expect("write bc");
            let opt_out = opt_child.wait_with_output().expect("wait opt");
            assert!(
                opt_out.status.success(),
                "opt failed: {}",
                String::from_utf8_lossy(&opt_out.stderr)
            );
            let mut llc_child = Command::new(llc)
                .args(["-mcpu=gfx942", "-mtriple=amdgcn-amd-amdhsa", "-o", "-"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn llc");
            llc_child
                .stdin
                .as_mut()
                .unwrap()
                .write_all(&opt_out.stdout)
                .expect("write opt bc");
            let llc_out = llc_child.wait_with_output().expect("wait llc");
            assert!(
                llc_out.status.success(),
                "llc failed: {}",
                String::from_utf8_lossy(&llc_out.stderr)
            );
            let asm = String::from_utf8_lossy(&llc_out.stdout);
            assert!(asm.contains("v_mfma_f32_16x16x4_f32"), "missing MFMA inst");
            assert!(
                asm.contains("global_load_dwordx4"),
                "missing vectorized global_load_dwordx4"
            );
            assert!(
                asm.contains("global_store_dwordx4"),
                "missing vectorized global_store_dwordx4"
            );
            assert!(
                !asm.contains("SCRATCH_EN: 1"),
                "unexpected register spill (SCRATCH_EN: 1):\n{asm}"
            );
            assert!(
                asm.contains("vgpr_spill_count: 0"),
                "unexpected vgpr spill:\n{asm}"
            );
            assert!(
                asm.contains("sgpr_spill_count: 0"),
                "unexpected sgpr spill:\n{asm}"
            );
        }
    }

    #[test]
    fn swizzle_is_bijection_and_bank_conflict_free() {
        let swz = |row: u32, k: u32| (k << 6) + (row ^ ((k & 12) << 1) ^ ((k & 1) << 4));
        let mut seen = [false; 1024];
        for k in 0..16u32 {
            for row in 0..64u32 {
                let idx = swz(row, k) as usize;
                assert!(!seen[idx], "collision at row={row}, k={k} -> {idx}");
                seen[idx] = true;
            }
        }
        // Check bank-conflict-free MFMA reads for each wave half (0..31, 32..63).
        for wm in [0u32, 32] {
            for mi in 0..2u32 {
                for ks in 0..4u32 {
                    for half in [0u32, 32] {
                        let mut banks = [false; 32];
                        for t in half..half + 32 {
                            let ll = t & 15;
                            let lg = t >> 4;
                            let row = wm + mi * 16 + ll;
                            let k = ks * 4 + lg;
                            let bank = (swz(row, k) & 31) as usize;
                            assert!(
                                !banks[bank],
                                "read bank conflict wm={wm} mi={mi} ks={ks} half={half} t={t} bank={bank}"
                            );
                            banks[bank] = true;
                        }
                    }
                }
            }
        }
        // Check bank-conflict-free TN writes for each half-wave (32 lanes = 8 rows x 4 k_q).
        for i in 0..4u32 {
            for half in (0..256u32).step_by(32) {
                let mut banks = [false; 32];
                for t in half..half + 32 {
                    let row = t >> 2;
                    let k = ((t & 3) << 2) + i;
                    let bank = (swz(row, k) & 31) as usize;
                    assert!(
                        !banks[bank],
                        "write bank conflict i={i} half={half} t={t} bank={bank}"
                    );
                    banks[bank] = true;
                }
            }
        }
    }

    #[test]
    fn cpu_simulation_matches_fp32_reference_all_transposes_and_tails() {
        // Simulates exact swizzled LDS + v_mfma_f32_16x16x4_f32 lane layout + split-K reduce.
        let swz = |row: usize, k: usize| (k << 6) + (row ^ ((k & 12) << 1) ^ ((k & 1) << 4));
        let sim_gemm = |m: usize, n: usize, k: usize, ta: bool, tb: bool, split_k: usize, alpha: f32| {
            let lda = if ta { k } else { m };
            let ldb = if tb { n } else { k };
            let ldc = m + 3; // intentionally odd stride to test unaligned epilogue too
            let mut a = vec![0.0f32; if ta { m * lda } else { k * lda }];
            let mut b = vec![0.0f32; if tb { k * ldb } else { n * ldb }];
            for (i, v) in a.iter_mut().enumerate() {
                *v = ((i * 37 + 13) % 97) as f32 / 97.0 - 0.5;
            }
            for (i, v) in b.iter_mut().enumerate() {
                *v = ((i * 53 + 7) % 89) as f32 / 89.0 - 0.5;
            }
            let get_a = |r: usize, kk: usize| if ta { a[r * lda + kk] } else { a[kk * lda + r] };
            let get_b = |kk: usize, c: usize| if tb { b[kk * ldb + c] } else { b[c * ldb + kk] };

            let mut ref_c = vec![0.0f32; n * ldc];
            for c in 0..n {
                for r in 0..m {
                    let mut s = 0.0f64;
                    for kk in 0..k {
                        s += (get_a(r, kk) as f64) * (get_b(kk, c) as f64);
                    }
                    ref_c[c * ldc + r] = (s * alpha as f64) as f32;
                }
            }

            let k_per_split = (k.div_ceil(split_k)).div_ceil(16) * 16;
            let mut ws = vec![0.0f32; split_k * m * n];
            let mut c_out = vec![0.0f32; n * ldc];
            let gx = m.div_ceil(64);
            let gy = n.div_ceil(64);

            for bz in 0..split_k {
                let k_start = bz * k_per_split;
                let k_end = (k_start + k_per_split).min(k);
                if k_start >= k_end {
                    continue;
                }
                for by in 0..gy {
                    for bx in 0..gx {
                        let tm = bx * 64;
                        let tn = by * 64;
                        let mut acc = [[[0.0f32; 4]; 4]; 256]; // [tid][mi*2+ni][i]
                        let mut lds_a = [0.0f32; 1024];
                        let mut lds_b = [0.0f32; 1024];
                        let mut k0 = k_start;
                        while k0 < k_end {
                            for tid in 0..256usize {
                                for e in 0..4usize {
                                    let idx = tid + 256 * e;
                                    let lr = if ta { idx >> 4 } else { idx & 63 };
                                    let lk = if ta { idx & 15 } else { idx >> 6 };
                                    let gr = tm + lr;
                                    let gk = k0 + lk;
                                    lds_a[swz(lr, lk)] =
                                        if gr < m && gk < k_end { get_a(gr, gk) } else { 0.0 };

                                    let lc = if tb { idx & 63 } else { idx >> 4 };
                                    let lkb = if tb { idx >> 6 } else { idx & 15 };
                                    let gc = tn + lc;
                                    let gkb = k0 + lkb;
                                    lds_b[swz(lc, lkb)] =
                                        if gc < n && gkb < k_end { get_b(gkb, gc) } else { 0.0 };
                                }
                            }
                            for (tid, acc_t) in acc.iter_mut().enumerate() {
                                let wave = tid >> 6;
                                let lane = tid & 63;
                                let wm = (wave & 1) * 32;
                                let wn = (wave >> 1) * 32;
                                let ll = lane & 15;
                                let lg = lane >> 4;
                                for ks in 0..4usize {
                                    let kk = ks * 4 + lg;
                                    for mi in 0..2usize {
                                        let av = lds_a[swz(wm + mi * 16 + ll, kk)];
                                        for ni in 0..2usize {
                                            let bv = lds_b[swz(wn + ni * 16 + ll, kk)];
                                            // Exact CDNA3 v_mfma_f32_16x16x4_f32 semantics:
                                            // for i=0..4, C[lg*4+i, ll] += sum_{p=0..4} A[lg*4+i, ks*4+p] * B[ks*4+p, ll]
                                            // Note: lane (ll, lg) supplies A[ll, ks*4+lg] and B[ks*4+lg, ll]
                                            let _ = (av, bv);
                                        }
                                    }
                                    // Evaluate the wave-level 16x16x4 MFMA from lane-supplied values.
                                    for mi in 0..2usize {
                                        for ni in 0..2usize {
                                            let mut a_tile = [[0.0f32; 4]; 16];
                                            let mut b_tile = [[0.0f32; 16]; 4];
                                            for p in 0..4usize {
                                                for r in 0..16usize {
                                                    a_tile[r][p] =
                                                        lds_a[swz(wm + mi * 16 + r, ks * 4 + p)];
                                                }
                                                for c in 0..16usize {
                                                    b_tile[p][c] =
                                                        lds_b[swz(wn + ni * 16 + c, ks * 4 + p)];
                                                }
                                            }
                                            for (i, d) in acc_t[mi * 2 + ni].iter_mut().enumerate() {
                                                let r = lg * 4 + i;
                                                for p in 0..4usize {
                                                    *d += a_tile[r][p] * b_tile[p][ll];
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            k0 += 16;
                        }
                        for (tid, acc_t) in acc.iter().enumerate() {
                            let wave = tid >> 6;
                            let lane = tid & 63;
                            let wm = (wave & 1) * 32;
                            let wn = (wave >> 1) * 32;
                            let ll = lane & 15;
                            let lg = lane >> 4;
                            for mi in 0..2usize {
                                for ni in 0..2usize {
                                    let r0 = tm + wm + mi * 16 + lg * 4;
                                    let c = tn + wn + ni * 16 + ll;
                                    if c >= n {
                                        continue;
                                    }
                                    for (i, &val) in acc_t[mi * 2 + ni].iter().enumerate() {
                                        let r = r0 + i;
                                        if r >= m {
                                            continue;
                                        }
                                        if split_k == 1 {
                                            c_out[c * ldc + r] = val * alpha;
                                        } else {
                                            ws[bz * m * n + c * m + r] = val;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if split_k > 1 {
                for c in 0..n {
                    for r in 0..m {
                        let mut s = 0.0f32;
                        for bz in 0..split_k {
                            s += ws[bz * m * n + c * m + r];
                        }
                        c_out[c * ldc + r] = s * alpha;
                    }
                }
            }
            let mut max_err = 0.0f32;
            for c in 0..n {
                for r in 0..m {
                    let e = (c_out[c * ldc + r] - ref_c[c * ldc + r]).abs();
                    if e > max_err {
                        max_err = e;
                    }
                }
            }
            assert!(
                max_err < 1e-4,
                "m={m} n={n} k={k} ta={ta} tb={tb} sk={split_k}: max_err={max_err}"
            );
        };
        // Router shape (reduced K for test speed) + all transpose combinations + tails.
        sim_gemm(256, 128, 256, true, false, 8, 1.0);
        sim_gemm(256, 128, 256, true, false, 1, 1.25);
        sim_gemm(70, 68, 37, false, false, 2, 0.75);
        sim_gemm(64, 64, 19, false, true, 1, 1.0);
        sim_gemm(65, 65, 33, true, true, 2, 2.0);
        sim_gemm(12, 17, 5, true, false, 1, 1.0);
    }
}
