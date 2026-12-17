//! Native AMDGPU xGMI4 multi-GPU collective & fused tensor-parallel kernels (`; AMDA_NCCL_XGMI_MODULE v1`).
//!
//! Emits LLVM AMDGPU IR for:
//! - One-Shot 4-slot coherent symmetric ring `AllReduce` (`<= 2 MiB`, `amda_nccl_xgmi_oneshot_{f32,f16,bf16}`)
//! - Two-Shot direct full-duplex / 2-phase xGMI4 `AllReduce` (`> 2 MiB`, `amda_nccl_xgmi_twoshot_{f32,f16,bf16}`)
//! - Direct xGMI4 `AllGather` (`amda_nccl_xgmi_allgather_b128`) & `ReduceScatter` (`amda_nccl_xgmi_reducescatter_{f32,f16,bf16}`)
//! - Standalone TP decode helpers (`amda_tp_residual_add_{f16,bf16,f32}`, `amda_tp_rmsnorm_{f16,bf16,f32}`)
//! - In-graph fused TP decode collectives (`amda_nccl_xgmi_oneshot_res_rmsnorm_{f16,bf16,f32}` and
//!   `amda_nccl_xgmi_gemv_ar_res_rmsnorm_{f16,bf16}`) collapsing GEMV + AllReduce + ResidualAdd + RMSNorm
//!   into a single AQL dispatch per GPU.
//!
//! All cross-GPU spin barriers use GPU-side per-workgroup monotonic epoch counters stored inside
//! coherent uncached VRAM (`ctrl_ptrs[0..nranks]`) with `fence syncscope("system")` + `atomic volatile`
//! ordering, making them completely safe under infinite CUDA Graph replays and multi-XCC `gfx942`.

use amda_elf::{IsaTarget, KernelArgMetadata, KernelMetadata, ValueKind};
use std::fmt::Write as _;

/// Text sentinel passed to `cuModuleLoadData` to load the native xGMI4 collective module.
pub const NCCL_XGMI_MODULE_SENTINEL: &str = "; AMDA_NCCL_XGMI_MODULE";
/// Shared AOT / artifact-cache key tag for [`emit_nccl_xgmi_llvm_ir`].
pub const NCCL_XGMI_AOT_TAG: &[u8] = b"; AMDA_NCCL_XGMI_MODULE v1";
/// Number of `amdgpu_kernel` entrypoints emitted by [`emit_nccl_xgmi_llvm_ir`].
pub const NCCL_XGMI_KERNEL_COUNT: usize = 21;

/// Fixed workgroup count for One-Shot AllReduce (`32 × 256 = 8,192` threads).
pub const NCCL_XGMI_ONESHOT_WGS: u32 = 32;
/// Default workgroup count for Two-Shot AllReduce / AllGather / ReduceScatter kernels.
pub const NCCL_XGMI_TWOSHOT_WGS: u32 = 64;
/// Workgroup thread count across all `amda_nccl_xgmi_*` and `amda_tp_*` kernels.
pub const NCCL_XGMI_BLOCK_THREADS: u32 = 256;
/// Required control-buffer size (in bytes) allocated per rank (`64 KiB`).
pub const NCCL_XGMI_CTRL_BYTES: usize = 64 * 1024;
/// Byte offset inside each rank's `64 KiB` control buffer storing `[stage_ptrs[0..8], stage_chunk_vec16]`.
pub const NCCL_XGMI_STAGE_PTRS_BYTE_OFF: usize = 61440;
/// Default staging chunk size (in bytes) per peer per slot for 2-slot chunked PUSH collectives (`16 MiB`).
pub const NCCL_XGMI_STAGE_CHUNK_BYTES: usize = 16 * 1024 * 1024;
/// Default max payload size (in bytes) handled by 4-slot One-Shot AllReduce (`2 MiB`).
pub const NCCL_XGMI_ONESHOT_MAX_BYTES: usize = 2 * 1024 * 1024;

// Control buffer `i32` word base indices (stride >= 512 WGs between disjoint arrays):
const CTRL_OS_EPOCH_BASE: u32 = 0;
const CTRL_OS_FLAG1_BASE: u32 = 512;
#[allow(dead_code)]
const CTRL_OS_DONE_BASE: u32 = 1024;

const CTRL_TS_EPOCH_BASE: u32 = 1536;
const CTRL_TS_FLAG1_BASE: u32 = 2048;
const CTRL_TS_FLAG2_BASE: u32 = 2560;
const CTRL_TS_MID_BASE: u32 = 3072;

const CTRL_AG_EPOCH_BASE: u32 = 3584;
const CTRL_AG_FLAG1_BASE: u32 = 4096;
const CTRL_AG_FLAG2_BASE: u32 = 4608;

const CTRL_RS_EPOCH_BASE: u32 = 5120;
const CTRL_RS_FLAG1_BASE: u32 = 5632;
const CTRL_RS_FLAG2_BASE: u32 = 6144;

const CTRL_TP_EPOCH_BASE: u32 = 6656;
const CTRL_TP_FLAG1_BASE: u32 = 7168;
#[allow(dead_code)]
const CTRL_TP_DONE_BASE: u32 = 7680;
const CTRL_TP_PARTIAL_SS_BASE: u32 = 8192; // 4 slots * 64 WGs = 256 f32s -> 8192..8448
const CTRL_TP_WG_ARRIVED_BASE: u32 = 8448; // 4 u32s -> 8448..8452
const CTRL_RS_MID_BASE: u32 = 9216;
const CTRL_TS_MID_EP_BASE: u32 = 9728;
const CTRL_RS_MID_EP_BASE: u32 = 10240;

const XGMI_DATALAYOUT: &str = concat!(
    "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128-",
    "i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-",
    "n32:64-S32-A5-G1-ni:7:8"
);

/// Returns `true` when `data` (optionally NUL terminated) requests the xGMI4 collective module.
pub fn is_nccl_xgmi_module_request(data: &[u8]) -> bool {
    let trimmed = data
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map_or(&data[..0], |start| &data[start..]);
    trimmed.starts_with(NCCL_XGMI_MODULE_SENTINEL.as_bytes())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ElemDtype {
    F32,
    F16,
    Bf16,
}

impl ElemDtype {
    const ALL: [Self; 3] = [Self::F32, Self::F16, Self::Bf16];

    const fn suffix(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
        }
    }

    const fn elem_bytes(self) -> u32 {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
        }
    }

    const fn elems_per_vec16(self) -> u32 {
        16 / self.elem_bytes()
    }

    const fn mem_ty(self) -> &'static str {
        match self {
            Self::F32 => "float",
            Self::F16 => "half",
            Self::Bf16 => "i16",
        }
    }
}

const fn target_wave_size(target: IsaTarget) -> u32 {
    target.native_wave_size()
}

const fn target_features(target: IsaTarget) -> &'static str {
    if target.native_wave_size() == 32 {
        "+wavefrontsize32,-wavefrontsize64"
    } else {
        "-wavefrontsize32,+wavefrontsize64"
    }
}

fn ptr_arg(name: &str, offset: u32) -> KernelArgMetadata {
    KernelArgMetadata {
        name: name.to_owned(),
        offset,
        size: 8,
        value_kind: ValueKind::GlobalBuffer,
    }
}

fn val_arg(name: &str, offset: u32, size: u32) -> KernelArgMetadata {
    KernelArgMetadata {
        name: name.to_owned(),
        offset,
        size,
        value_kind: ValueKind::ByValue,
    }
}

/// Returns AMDGPU kernel metadata for a kernel emitted inside [`emit_nccl_xgmi_llvm_ir`].
pub fn nccl_xgmi_kernel_metadata(target: IsaTarget, name: &str) -> Option<KernelMetadata> {
    let mut args = Vec::new();
    let sym = |prefix: &str, count: usize, off: &mut u32, args: &mut Vec<KernelArgMetadata>| {
        for i in 0..count {
            args.push(ptr_arg(&format!("{prefix}{i}"), *off));
            *off += 8;
        }
    };
    let mut off = 0u32;
    let group_fixed = if name.starts_with("amda_nccl_xgmi_oneshot_res_rmsnorm_") {
        args.push(ptr_arg("send_ptr", 0));
        args.push(ptr_arg("ar_out_ptr", 8));
        args.push(ptr_arg("residual_ptr", 16));
        args.push(ptr_arg("hidden_out_ptr", 24));
        args.push(ptr_arg("weight_ptr", 32));
        args.push(ptr_arg("norm_out_ptr", 40));
        off = 48;
        sym("sym", 8, &mut off, &mut args);
        sym("ctrl", 8, &mut off, &mut args);
        args.push(val_arg("rank", off, 4));
        args.push(val_arg("nranks", off + 4, 4));
        args.push(val_arg("count", off + 8, 8));
        args.push(val_arg("op_flags", off + 16, 4));
        args.push(val_arg("slot_stride_bytes", off + 24, 8));
        args.push(val_arg("eps", off + 32, 4));
        off += 36;
        2056
    } else if name.starts_with("amda_nccl_xgmi_gemv_ar_res_rmsnorm_") {
        args.push(ptr_arg("W_ptr", 0));
        args.push(ptr_arg("X_ptr", 8));
        args.push(ptr_arg("ar_out_ptr", 16));
        args.push(ptr_arg("residual_ptr", 24));
        args.push(ptr_arg("hidden_out_ptr", 32));
        args.push(ptr_arg("weight_ptr", 40));
        args.push(ptr_arg("norm_out_ptr", 48));
        off = 56;
        sym("sym", 8, &mut off, &mut args);
        sym("ctrl", 8, &mut off, &mut args);
        args.push(val_arg("rank", off, 4));
        args.push(val_arg("nranks", off + 4, 4));
        args.push(val_arg("m_rows", off + 8, 4));
        args.push(val_arg("k_cols", off + 12, 4));
        args.push(val_arg("op_flags", off + 16, 4));
        args.push(val_arg("slot_stride_bytes", off + 24, 8));
        args.push(val_arg("eps", off + 32, 4));
        off += 36;
        2056
    } else if name.starts_with("amda_nccl_xgmi_oneshot_") {
        args.push(ptr_arg("send_ptr", 0));
        args.push(ptr_arg("recv_ptr", 8));
        off = 16;
        sym("sym", 8, &mut off, &mut args);
        sym("ctrl", 8, &mut off, &mut args);
        args.push(val_arg("rank", off, 4));
        args.push(val_arg("nranks", off + 4, 4));
        args.push(val_arg("nvec16", off + 8, 8));
        args.push(val_arg("op_flags", off + 16, 4));
        args.push(val_arg("slot_stride_bytes", off + 24, 8));
        off += 32;
        4
    } else if name.starts_with("amda_nccl_xgmi_twoshot_")
        || name.starts_with("amda_nccl_xgmi_reducescatter_")
        || name == "amda_nccl_xgmi_allgather_b128"
    {
        sym("send", 8, &mut off, &mut args);
        sym("recv", 8, &mut off, &mut args);
        sym("ctrl", 8, &mut off, &mut args);
        args.push(val_arg("rank", off, 4));
        args.push(val_arg("nranks", off + 4, 4));
        args.push(val_arg("nvec16", off + 8, 8));
        args.push(val_arg("op_flags", off + 16, 4));
        off += 20;
        4
    } else if name.starts_with("amda_tp_residual_add_") {
        args.push(ptr_arg("hidden_out", 0));
        args.push(ptr_arg("ar_in", 8));
        args.push(ptr_arg("residual_in", 16));
        args.push(val_arg("count", 24, 8));
        off = 32;
        0
    } else if name.starts_with("amda_tp_rmsnorm_") {
        args.push(ptr_arg("norm_out", 0));
        args.push(ptr_arg("hidden_in", 8));
        args.push(ptr_arg("weight", 16));
        args.push(val_arg("count", 24, 8));
        args.push(val_arg("eps", 32, 4));
        off = 36;
        1024
    } else {
        return None;
    };

    Some(KernelMetadata {
        name: name.to_owned(),
        symbol: format!("{name}.kd"),
        kernarg_segment_size: off,
        group_segment_fixed_size: group_fixed,
        private_segment_fixed_size: 0,
        wavefront_size: target_wave_size(target),
        max_flat_workgroup_size: NCCL_XGMI_BLOCK_THREADS,
        args,
    })
}

/// Emits complete native AMDGPU LLVM IR (`amdgcn-amd-amdhsa`) for all 21 xGMI4 collective & TP kernels.
pub fn emit_nccl_xgmi_llvm_ir(target: IsaTarget) -> String {
    let mut out = String::with_capacity(96 * 1024);
    let _ = writeln!(out, "; AMDA_NCCL_XGMI_MODULE v1 ({target})");
    let _ = writeln!(out, "target datalayout = \"{XGMI_DATALAYOUT}\"");
    let _ = writeln!(out, "target triple = \"amdgcn-amd-amdhsa\"\n");

    out.push_str(
        "@amda_xgmi.lds_epoch = internal unnamed_addr addrspace(3) global i32 poison, align 4\n\
         @amda_xgmi.lds_ss = internal unnamed_addr addrspace(3) global [256 x float] poison, align 16\n\
         @amda_xgmi.lds_h = internal unnamed_addr addrspace(3) global [256 x float] poison, align 16\n\
         @amda_xgmi.lds_inv_rms = internal unnamed_addr addrspace(3) global float poison, align 4\n\n\
         declare i32 @llvm.amdgcn.workitem.id.x() #1\n\
         declare i32 @llvm.amdgcn.workgroup.id.x() #1\n\
         declare ptr addrspace(4) @llvm.amdgcn.dispatch.ptr() #1\n\
         declare void @llvm.amdgcn.s.barrier() #2\n\
         declare i32 @llvm.amdgcn.ds.swizzle(i32, i32 immarg) #3\n\
         declare i32 @llvm.amdgcn.ds.bpermute(i32, i32) #3\n\
         declare float @llvm.sqrt.f32(float) #1\n\
         declare float @llvm.fma.f32(float, float, float) #1\n\n",
    );

    emit_peer_select_helper(&mut out);
    emit_dtype_conversion_helpers(&mut out);

    for dt in ElemDtype::ALL {
        emit_oneshot_kernel(&mut out, dt);
        emit_twoshot_kernel(&mut out, dt);
        emit_reducescatter_kernel(&mut out, dt);
        emit_tp_residual_add_kernel(&mut out, dt);
        emit_tp_rmsnorm_kernel(&mut out, dt);
        emit_oneshot_res_rmsnorm_kernel(&mut out, dt, target_wave_size(target));
        if dt != ElemDtype::F32 {
            emit_gemv_ar_res_rmsnorm_kernel(&mut out, dt, target_wave_size(target));
        }
    }
    emit_allgather_b128_kernel(&mut out);

    let _ = writeln!(
        out,
        "attributes #0 = {{ \"amdgpu-flat-work-group-size\"=\"256,256\" \"target-cpu\"=\"{}\" \"target-features\"=\"{}\" \"uniform-work-group-size\"=\"true\" }}",
        target.as_str(),
        target_features(target)
    );
    out.push_str(
        "attributes #1 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }\n\
         attributes #2 = { convergent nocallback nofree nounwind willreturn }\n\
         attributes #3 = { convergent nocallback nofree nosync nounwind willreturn memory(none) }\n\
         attributes #4 = { alwaysinline nounwind }\n\n\
         !0 = !{i32 1}\n",
    );
    out
}

fn emit_peer_select_helper(out: &mut String) {
    out.push_str(
        "define internal ptr addrspace(1) @__amda_sel8(\
         i32 %idx, \
         ptr addrspace(1) %p0, ptr addrspace(1) %p1, ptr addrspace(1) %p2, ptr addrspace(1) %p3, \
         ptr addrspace(1) %p4, ptr addrspace(1) %p5, ptr addrspace(1) %p6, ptr addrspace(1) %p7\
         ) #1 {\n\
         entry:\n\
         \x20 %c1 = icmp eq i32 %idx, 1\n\
         \x20 %s1 = select i1 %c1, ptr addrspace(1) %p1, ptr addrspace(1) %p0\n\
         \x20 %c2 = icmp eq i32 %idx, 2\n\
         \x20 %s2 = select i1 %c2, ptr addrspace(1) %p2, ptr addrspace(1) %s1\n\
         \x20 %c3 = icmp eq i32 %idx, 3\n\
         \x20 %s3 = select i1 %c3, ptr addrspace(1) %p3, ptr addrspace(1) %s2\n\
         \x20 %c4 = icmp eq i32 %idx, 4\n\
         \x20 %s4 = select i1 %c4, ptr addrspace(1) %p4, ptr addrspace(1) %s3\n\
         \x20 %c5 = icmp eq i32 %idx, 5\n\
         \x20 %s5 = select i1 %c5, ptr addrspace(1) %p5, ptr addrspace(1) %s4\n\
         \x20 %c6 = icmp eq i32 %idx, 6\n\
         \x20 %s6 = select i1 %c6, ptr addrspace(1) %p6, ptr addrspace(1) %s5\n\
         \x20 %c7 = icmp eq i32 %idx, 7\n\
         \x20 %s7 = select i1 %c7, ptr addrspace(1) %p7, ptr addrspace(1) %s6\n\
         \x20 ret ptr addrspace(1) %s7\n\
         }\n\n",
    );
}

fn emit_dtype_conversion_helpers(out: &mut String) {
    out.push_str(
        "define internal float @__amda_bf16_to_f32(i16 %v) #1 {\n\
         \x20 %z = zext i16 %v to i32\n\
         \x20 %s = shl i32 %z, 16\n\
         \x20 %f = bitcast i32 %s to float\n\
         \x20 ret float %f\n\
         }\n\n\
         define internal i16 @__amda_f32_to_bf16(float %f) #1 {\n\
         \x20 %u = bitcast float %f to i32\n\
         \x20 %hi16 = lshr i32 %u, 16\n\
         \x20 %lsb = and i32 %hi16, 1\n\
         \x20 %bias = add i32 %lsb, 32767\n\
         \x20 %rnd = add i32 %u, %bias\n\
         \x20 %sh = lshr i32 %rnd, 16\n\
         \x20 %out = trunc i32 %sh to i16\n\
         \x20 ret i16 %out\n\
         }\n\n\
         define internal <8 x float> @__amda_unpack_vec16_f16(<4 x i32> %v) #1 {\n\
         \x20 %h8 = bitcast <4 x i32> %v to <8 x half>\n\
         \x20 %f8 = fpext <8 x half> %h8 to <8 x float>\n\
         \x20 ret <8 x float> %f8\n\
         }\n\n\
         define internal <4 x i32> @__amda_pack_vec16_f16(<8 x float> %f8) #1 {\n\
         \x20 %h8 = fptrunc <8 x float> %f8 to <8 x half>\n\
         \x20 %v = bitcast <8 x half> %h8 to <4 x i32>\n\
         \x20 ret <4 x i32> %v\n\
         }\n\n\
         define internal <8 x float> @__amda_unpack_vec16_bf16(<4 x i32> %v) #1 {\n\
         \x20 %u8 = bitcast <4 x i32> %v to <8 x i16>\n\
         \x20 %z8 = zext <8 x i16> %u8 to <8 x i32>\n\
         \x20 %s8 = shl <8 x i32> %z8, <i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16>\n\
         \x20 %f8 = bitcast <8 x i32> %s8 to <8 x float>\n\
         \x20 ret <8 x float> %f8\n\
         }\n\n\
         define internal <4 x i32> @__amda_pack_vec16_bf16(<8 x float> %f8) #1 {\n\
         \x20 %u8 = bitcast <8 x float> %f8 to <8 x i32>\n\
         \x20 %hi = lshr <8 x i32> %u8, <i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16>\n\
         \x20 %lsb = and <8 x i32> %hi, <i32 1, i32 1, i32 1, i32 1, i32 1, i32 1, i32 1, i32 1>\n\
         \x20 %bias = add <8 x i32> %lsb, <i32 32767, i32 32767, i32 32767, i32 32767, i32 32767, i32 32767, i32 32767, i32 32767>\n\
         \x20 %rnd = add <8 x i32> %u8, %bias\n\
         \x20 %sh = lshr <8 x i32> %rnd, <i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16, i32 16>\n\
         \x20 %b8 = trunc <8 x i32> %sh to <8 x i16>\n\
         \x20 %v = bitcast <8 x i16> %b8 to <4 x i32>\n\
         \x20 ret <4 x i32> %v\n\
         }\n\n",
    );
}

fn emit_ctrl_args_sig() -> &'static str {
    "ptr addrspace(1) %ctrl0, ptr addrspace(1) %ctrl1, ptr addrspace(1) %ctrl2, ptr addrspace(1) %ctrl3, \
     ptr addrspace(1) %ctrl4, ptr addrspace(1) %ctrl5, ptr addrspace(1) %ctrl6, ptr addrspace(1) %ctrl7"
}

/// Emits an AQL dispatch-packet read of `grid_size_x` (`gridDim.x * blockDim.x`, byte offset 12),
/// avoiding AMDHSA Code Object v5's 256-byte implicit kernarg block when querying grid stride.
fn emit_grid_stride32(out: &mut String, pfx: &str, dst: &str) {
    let _ = writeln!(
        out,
        "  %{pfx}_gs_dp = call ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()\n\
         \x20 %{pfx}_gsx_ptr = getelementptr inbounds i8, ptr addrspace(4) %{pfx}_gs_dp, i32 12\n\
         \x20 {dst} = load i32, ptr addrspace(4) %{pfx}_gsx_ptr, align 4"
    );
}

fn emit_peer_args_sig(prefix: &str) -> String {
    format!(
        "ptr addrspace(1) %{prefix}0, ptr addrspace(1) %{prefix}1, ptr addrspace(1) %{prefix}2, ptr addrspace(1) %{prefix}3, \
         ptr addrspace(1) %{prefix}4, ptr addrspace(1) %{prefix}5, ptr addrspace(1) %{prefix}6, ptr addrspace(1) %{prefix}7"
    )
}

fn emit_epoch_prologue(out: &mut String, pfx: &str, epoch_base: u32) {
    let _ = writeln!(
        out,
        "  %{pfx}_tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %{pfx}_wg = call i32 @llvm.amdgcn.workgroup.id.x()\n\
         \x20 %{pfx}_my_ctrl = call ptr addrspace(1) @__amda_sel8(i32 %rank, ptr addrspace(1) %ctrl0, ptr addrspace(1) %ctrl1, ptr addrspace(1) %ctrl2, ptr addrspace(1) %ctrl3, ptr addrspace(1) %ctrl4, ptr addrspace(1) %ctrl5, ptr addrspace(1) %ctrl6, ptr addrspace(1) %ctrl7)\n\
         \x20 %{pfx}_is_t0 = icmp eq i32 %{pfx}_tid, 0\n\
         \x20 br i1 %{pfx}_is_t0, label %{pfx}_ep_inc, label %{pfx}_ep_sync\n\
         {pfx}_ep_inc:\n\
         \x20 %{pfx}_ep_off = add i32 %{pfx}_wg, {epoch_base}\n\
         \x20 %{pfx}_ep_off64 = zext i32 %{pfx}_ep_off to i64\n\
         \x20 %{pfx}_ep_ptr = getelementptr inbounds i32, ptr addrspace(1) %{pfx}_my_ctrl, i64 %{pfx}_ep_off64\n\
         \x20 %{pfx}_ep_prev = load volatile i32, ptr addrspace(1) %{pfx}_ep_ptr, align 4\n\
         \x20 %{pfx}_ep_next = add i32 %{pfx}_ep_prev, 1\n\
         \x20 store volatile i32 %{pfx}_ep_next, ptr addrspace(1) %{pfx}_ep_ptr, align 4\n\
         \x20 store i32 %{pfx}_ep_next, ptr addrspace(3) @amda_xgmi.lds_epoch, align 4\n\
         \x20 br label %{pfx}_ep_sync\n\
         {pfx}_ep_sync:\n\
         \x20 call void @llvm.amdgcn.s.barrier()\n\
         \x20 %{pfx}_epoch = load i32, ptr addrspace(3) @amda_xgmi.lds_epoch, align 4"
    );
}

/// Emits a cross-GPU workgroup spin barrier waiting until all `nranks` peers publish `flag_base[wg] >= target_val`.
///
/// If `do_release` is true, rank `rank` publishes `target_val` into its own `flag_base[wg]` after a
/// `fence syncscope("system") release`. Always performs `s_barrier` and `fence syncscope("system") acquire`
/// once all peers have arrived.
fn emit_xgmi_wg_barrier(
    out: &mut String,
    pfx: &str,
    tag: &str,
    flag_base: u32,
    target_val: &str,
    do_release: bool,
) {
    let lp = format!("{pfx}_{tag}");
    let _ = writeln!(
        out,
        "  call void @llvm.amdgcn.s.barrier()\n\
         \x20 %{lp}_is_t0 = icmp eq i32 %{pfx}_tid, 0\n\
         \x20 br i1 %{lp}_is_t0, label %{lp}_t0, label %{lp}_join\n\
         {lp}_t0:\n\
         \x20 %{lp}_foff = add i32 %{pfx}_wg, {flag_base}\n\
         \x20 %{lp}_foff64 = zext i32 %{lp}_foff to i64"
    );
    if do_release {
        let _ = writeln!(
            out,
            "  fence release\n\
             \x20 %{lp}_myf = getelementptr inbounds i32, ptr addrspace(1) %{pfx}_my_ctrl, i64 %{lp}_foff64\n\
             \x20 store atomic volatile i32 {target_val}, ptr addrspace(1) %{lp}_myf release, align 4"
        );
    }
    let _ = writeln!(
        out,
        "  br label %{lp}_peer_loop\n\
         {lp}_peer_loop:\n\
         \x20 %{lp}_p = phi i32 [ 0, %{lp}_t0 ], [ %{lp}_p_next, %{lp}_peer_done ]\n\
         \x20 %{lp}_more = icmp ult i32 %{lp}_p, %nranks\n\
         \x20 br i1 %{lp}_more, label %{lp}_check_self, label %{lp}_join\n\
         {lp}_check_self:\n\
         \x20 %{lp}_is_self = icmp eq i32 %{lp}_p, %rank\n\
         \x20 br i1 %{lp}_is_self, label %{lp}_peer_done, label %{lp}_get_p\n\
         {lp}_get_p:\n\
         \x20 %{lp}_pctrl = call ptr addrspace(1) @__amda_sel8(i32 %{lp}_p, ptr addrspace(1) %ctrl0, ptr addrspace(1) %ctrl1, ptr addrspace(1) %ctrl2, ptr addrspace(1) %ctrl3, ptr addrspace(1) %ctrl4, ptr addrspace(1) %ctrl5, ptr addrspace(1) %ctrl6, ptr addrspace(1) %ctrl7)\n\
         \x20 %{lp}_pf = getelementptr inbounds i32, ptr addrspace(1) %{lp}_pctrl, i64 %{lp}_foff64\n\
         \x20 br label %{lp}_spin\n\
         {lp}_spin:\n\
         \x20 %{lp}_got = load atomic volatile i32, ptr addrspace(1) %{lp}_pf acquire, align 4\n\
         \x20 %{lp}_diff = sub i32 %{lp}_got, {target_val}\n\
         \x20 %{lp}_ok = icmp ult i32 %{lp}_diff, 2147483648\n\
         \x20 br i1 %{lp}_ok, label %{lp}_peer_done, label %{lp}_spin\n\
         {lp}_peer_done:\n\
         \x20 %{lp}_p_next = add i32 %{lp}_p, 1\n\
         \x20 br label %{lp}_peer_loop\n\
         {lp}_join:\n\
         \x20 call void @llvm.amdgcn.s.barrier()\n\
         \x20 fence acquire"
    );
}

/// Emits an uncached cross-GPU workgroup spin barrier waiting until all `nranks` peers publish
/// `flag_base[wg] >= target_val`, without `buffer_wbl2`/`buffer_inv` (safe when payload/ctrl use
/// uncached coherent VRAM / `!nontemporal !0` ordering).
fn emit_xgmi_wg_barrier_uncached(
    out: &mut String,
    pfx: &str,
    tag: &str,
    flag_base: u32,
    target_val: &str,
    do_release: bool,
) {
    let lp = format!("{pfx}_{tag}");
    let _ = writeln!(
        out,
        "  call void @llvm.amdgcn.s.barrier()\n\
         \x20 %{lp}_is_t0 = icmp eq i32 %{pfx}_tid, 0\n\
         \x20 br i1 %{lp}_is_t0, label %{lp}_t0, label %{lp}_join\n\
         {lp}_t0:\n\
         \x20 %{lp}_foff = add i32 %{pfx}_wg, {flag_base}\n\
         \x20 %{lp}_foff64 = zext i32 %{lp}_foff to i64"
    );
    if do_release {
        let _ = writeln!(
            out,
            "  %{lp}_myf = getelementptr inbounds i32, ptr addrspace(1) %{pfx}_my_ctrl, i64 %{lp}_foff64\n\
             \x20 store atomic volatile i32 {target_val}, ptr addrspace(1) %{lp}_myf syncscope(\"agent\") release, align 4"
        );
    }
    let _ = writeln!(
        out,
        "  br label %{lp}_peer_loop\n\
         {lp}_peer_loop:\n\
         \x20 %{lp}_p = phi i32 [ 0, %{lp}_t0 ], [ %{lp}_p_next, %{lp}_peer_done ]\n\
         \x20 %{lp}_more = icmp ult i32 %{lp}_p, %nranks\n\
         \x20 br i1 %{lp}_more, label %{lp}_check_self, label %{lp}_join\n\
         {lp}_check_self:\n\
         \x20 %{lp}_is_self = icmp eq i32 %{lp}_p, %rank\n\
         \x20 br i1 %{lp}_is_self, label %{lp}_peer_done, label %{lp}_get_p\n\
         {lp}_get_p:\n\
         \x20 %{lp}_pctrl = call ptr addrspace(1) @__amda_sel8(i32 %{lp}_p, ptr addrspace(1) %ctrl0, ptr addrspace(1) %ctrl1, ptr addrspace(1) %ctrl2, ptr addrspace(1) %ctrl3, ptr addrspace(1) %ctrl4, ptr addrspace(1) %ctrl5, ptr addrspace(1) %ctrl6, ptr addrspace(1) %ctrl7)\n\
         \x20 %{lp}_pf = getelementptr inbounds i32, ptr addrspace(1) %{lp}_pctrl, i64 %{lp}_foff64\n\
         \x20 br label %{lp}_spin\n\
         {lp}_spin:\n\
         \x20 %{lp}_got = load atomic volatile i32, ptr addrspace(1) %{lp}_pf syncscope(\"agent\") acquire, align 4\n\
         \x20 %{lp}_diff = sub i32 %{lp}_got, {target_val}\n\
         \x20 %{lp}_ok = icmp ult i32 %{lp}_diff, 2147483648\n\
         \x20 br i1 %{lp}_ok, label %{lp}_peer_done, label %{lp}_spin\n\
         {lp}_peer_done:\n\
         \x20 %{lp}_p_next = add i32 %{lp}_p, 1\n\
         \x20 br label %{lp}_peer_loop\n\
         {lp}_join:\n\
         \x20 call void @llvm.amdgcn.s.barrier()"
    );
}

#[allow(dead_code)]
fn emit_xgmi_wg_nonblocking_release(
    out: &mut String,
    pfx: &str,
    tag: &str,
    flag_base: u32,
    val: &str,
) {
    let lp = format!("{pfx}_{tag}");
    let _ = writeln!(
        out,
        "  call void @llvm.amdgcn.s.barrier()\n\
         \x20 %{lp}_t0 = icmp eq i32 %{pfx}_tid, 0\n\
         \x20 br i1 %{lp}_t0, label %{lp}_pub, label %{lp}_done\n\
         {lp}_pub:\n\
         \x20 fence release\n\
         \x20 %{lp}_foff = add i32 %{pfx}_wg, {flag_base}\n\
         \x20 %{lp}_foff64 = zext i32 %{lp}_foff to i64\n\
         \x20 %{lp}_myf = getelementptr inbounds i32, ptr addrspace(1) %{pfx}_my_ctrl, i64 %{lp}_foff64\n\
         \x20 store atomic volatile i32 {val}, ptr addrspace(1) %{lp}_myf release, align 4\n\
         \x20 br label %{lp}_done\n\
         {lp}_done:"
    );
}

fn emit_vec16_unpack_add_into(
    out: &mut String,
    pfx: &str,
    dt: ElemDtype,
    acc_in: &str,
    vec16_val: &str,
    dst_reg: &str,
) {
    match dt {
        ElemDtype::F32 => {
            let _ = writeln!(
                out,
                "  %{pfx}_f4 = bitcast <4 x i32> {vec16_val} to <4 x float>\n\
                 \x20 {dst_reg} = fadd <4 x float> {acc_in}, %{pfx}_f4"
            );
        }
        ElemDtype::F16 | ElemDtype::Bf16 => {
            let fn_name = if dt == ElemDtype::F16 {
                "@__amda_unpack_vec16_f16"
            } else {
                "@__amda_unpack_vec16_bf16"
            };
            let _ = writeln!(
                out,
                "  %{pfx}_f8 = call <8 x float> {fn_name}(<4 x i32> {vec16_val})\n\
                 \x20 {dst_reg} = fadd <8 x float> {acc_in}, %{pfx}_f8"
            );
        }
    }
}

fn emit_vec16_scale_and_pack(
    out: &mut String,
    pfx: &str,
    dt: ElemDtype,
    acc_val: &str,
    is_avg: &str,
    inv_n_f32: &str,
) -> String {
    match dt {
        ElemDtype::F32 => {
            let _ = writeln!(
                out,
                "  %{pfx}_s0 = insertelement <4 x float> poison, float {inv_n_f32}, i32 0\n\
                 \x20 %{pfx}_svec = shufflevector <4 x float> %{pfx}_s0, <4 x float> poison, <4 x i32> zeroinitializer\n\
                 \x20 %{pfx}_avg = fmul <4 x float> {acc_val}, %{pfx}_svec\n\
                 \x20 %{pfx}_fin = select i1 {is_avg}, <4 x float> %{pfx}_avg, <4 x float> {acc_val}\n\
                 \x20 %{pfx}_out = bitcast <4 x float> %{pfx}_fin to <4 x i32>"
            );
            format!("%{pfx}_out")
        }
        ElemDtype::F16 | ElemDtype::Bf16 => {
            let pack_fn = if dt == ElemDtype::F16 {
                "@__amda_pack_vec16_f16"
            } else {
                "@__amda_pack_vec16_bf16"
            };
            let _ = writeln!(
                out,
                "  %{pfx}_s0 = insertelement <8 x float> poison, float {inv_n_f32}, i32 0\n\
                 \x20 %{pfx}_svec = shufflevector <8 x float> %{pfx}_s0, <8 x float> poison, <8 x i32> zeroinitializer\n\
                 \x20 %{pfx}_avg = fmul <8 x float> {acc_val}, %{pfx}_svec\n\
                 \x20 %{pfx}_fin = select i1 {is_avg}, <8 x float> %{pfx}_avg, <8 x float> {acc_val}\n\
                 \x20 %{pfx}_out = call <4 x i32> {pack_fn}(<8 x float> %{pfx}_fin)"
            );
            format!("%{pfx}_out")
        }
    }
}

const fn acc_vec_ty(dt: ElemDtype) -> &'static str {
    match dt {
        ElemDtype::F32 => "<4 x float>",
        ElemDtype::F16 | ElemDtype::Bf16 => "<8 x float>",
    }
}

/// Emits 8 rank-rotated pointer SSA values (`%{out_pfx}_0`..`%{out_pfx}_7`) for `nranks == 8`
/// using `(rank + k) & 7`, with optional `i8` byte offset added once outside the hot loop.
fn emit_rotated_ptr8(
    out: &mut String,
    pfx: &str,
    out_pfx: &str,
    arg_prefix: &str,
    byte_off: Option<&str>,
) {
    let args = format!(
        "ptr addrspace(1) %{arg_prefix}0, ptr addrspace(1) %{arg_prefix}1, ptr addrspace(1) %{arg_prefix}2, ptr addrspace(1) %{arg_prefix}3, \
         ptr addrspace(1) %{arg_prefix}4, ptr addrspace(1) %{arg_prefix}5, ptr addrspace(1) %{arg_prefix}6, ptr addrspace(1) %{arg_prefix}7"
    );
    for k in 0..8 {
        let sum = format!("%{pfx}_rot_sum_{out_pfx}_{k}");
        let idx = format!("%{pfx}_rot_idx_{out_pfx}_{k}");
        let raw = format!("%{pfx}_rot_raw_{out_pfx}_{k}");
        let dst = format!("%{out_pfx}_{k}");
        let _ = writeln!(
            out,
            "  {sum} = add i32 %rank, {k}\n\
             \x20 {idx} = and i32 {sum}, 7"
        );
        if let Some(off) = byte_off {
            let _ = writeln!(
                out,
                "  {raw} = call ptr addrspace(1) @__amda_sel8(i32 {idx}, {args})\n\
                 \x20 {dst} = getelementptr inbounds i8, ptr addrspace(1) {raw}, i64 {off}"
            );
        } else {
            let _ = writeln!(
                out,
                "  {dst} = call ptr addrspace(1) @__amda_sel8(i32 {idx}, {args})"
            );
        }
    }
}

/// Emits a 3-level balanced binary reduction across 8 already-loaded `<4 x i32>` vectors.
fn emit_tree_sum8_vec16(
    out: &mut String,
    pfx: &str,
    dt: ElemDtype,
    vals: [&str; 8],
) -> String {
    let mut unpacked = [
        String::new(),
        String::new(),
        String::new(),
        String::new(),
        String::new(),
        String::new(),
        String::new(),
        String::new(),
    ];
    for (k, v) in vals.iter().enumerate() {
        let uk = format!("%{pfx}_u{k}");
        match dt {
            ElemDtype::F32 => {
                let _ = writeln!(out, "  {uk} = bitcast <4 x i32> {v} to <4 x float>");
            }
            ElemDtype::F16 | ElemDtype::Bf16 => {
                let fn_name = if dt == ElemDtype::F16 {
                    "@__amda_unpack_vec16_f16"
                } else {
                    "@__amda_unpack_vec16_bf16"
                };
                let _ = writeln!(out, "  {uk} = call <8 x float> {fn_name}(<4 x i32> {v})");
            }
        }
        unpacked[k] = uk;
    }
    let vty = acc_vec_ty(dt);
    let _ = writeln!(
        out,
        "  %{pfx}_s01 = fadd {vty} {}, {}\n\
         \x20 %{pfx}_s23 = fadd {vty} {}, {}\n\
         \x20 %{pfx}_s45 = fadd {vty} {}, {}\n\
         \x20 %{pfx}_s67 = fadd {vty} {}, {}\n\
         \x20 %{pfx}_s03 = fadd {vty} %{pfx}_s01, %{pfx}_s23\n\
         \x20 %{pfx}_s47 = fadd {vty} %{pfx}_s45, %{pfx}_s67\n\
         \x20 %{pfx}_sum8 = fadd {vty} %{pfx}_s03, %{pfx}_s47",
        unpacked[0],
        unpacked[1],
        unpacked[2],
        unpacked[3],
        unpacked[4],
        unpacked[5],
        unpacked[6],
        unpacked[7]
    );
    format!("%{pfx}_sum8")
}

fn emit_oneshot_kernel(out: &mut String, dt: ElemDtype) {
    let kname = format!("amda_nccl_xgmi_oneshot_{}", dt.suffix());
    let sym_sig = emit_peer_args_sig("sym");
    let ctrl_sig = emit_ctrl_args_sig();
    let acc_ty = acc_vec_ty(dt);

    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) readonly %send_ptr, ptr addrspace(1) %recv_ptr, \
         {sym_sig}, {ctrl_sig}, \
         i32 %rank, i32 %nranks, i64 %nvec16, i32 %op_flags, i64 %slot_stride_bytes) #0 {{\n\
         entry:"
    );
    emit_epoch_prologue(out, "os", CTRL_OS_EPOCH_BASE);
    let _ = writeln!(
        out,
        "  %os_slot = and i32 %os_epoch, 3\n\
         \x20 %os_slot64 = zext i32 %os_slot to i64\n\
         \x20 %os_slot_off = mul i64 %os_slot64, %slot_stride_bytes\n\
         \x20 %os_mysym_base = call ptr addrspace(1) @__amda_sel8(i32 %rank, ptr addrspace(1) %sym0, ptr addrspace(1) %sym1, ptr addrspace(1) %sym2, ptr addrspace(1) %sym3, ptr addrspace(1) %sym4, ptr addrspace(1) %sym5, ptr addrspace(1) %sym6, ptr addrspace(1) %sym7)\n\
         \x20 %os_mysym = getelementptr inbounds i8, ptr addrspace(1) %os_mysym_base, i64 %os_slot_off"
    );
    emit_grid_stride32(out, "os", "%os_stride32");
    let _ = writeln!(
        out,
        "  %os_stride64 = zext i32 %os_stride32 to i64\n\
         \x20 %os_base32 = shl i32 %os_wg, 8\n\
         \x20 %os_gtid32 = add i32 %os_base32, %os_tid\n\
         \x20 %os_idx0 = zext i32 %os_gtid32 to i64\n\
         \x20 br label %os_cp_loop"
    );
    let _ = writeln!(
        out,
        "os_cp_loop:\n\
         \x20 %os_v = phi i64 [ %os_idx0, %os_ep_sync ], [ %os_v_next, %os_cp_body ]\n\
         \x20 %os_cp_ok = icmp ult i64 %os_v, %nvec16\n\
         \x20 br i1 %os_cp_ok, label %os_cp_body, label %os_bar1\n\
         os_cp_body:\n\
         \x20 %os_sp = getelementptr inbounds <4 x i32>, ptr addrspace(1) %send_ptr, i64 %os_v\n\
         \x20 %os_dp = getelementptr inbounds <4 x i32>, ptr addrspace(1) %os_mysym, i64 %os_v\n\
         \x20 %os_val = load <4 x i32>, ptr addrspace(1) %os_sp, align 16\n\
         \x20 store <4 x i32> %os_val, ptr addrspace(1) %os_dp, align 16, !nontemporal !0\n\
         \x20 %os_v_next = add i64 %os_v, %os_stride64\n\
         \x20 br label %os_cp_loop\n\
         os_bar1:"
    );
    emit_xgmi_wg_barrier_uncached(out, "os", "b1", CTRL_OS_FLAG1_BASE, "%os_epoch", true);
    let _ = writeln!(
        out,
        "  %os_avg_bit = and i32 %op_flags, 1\n\
         \x20 %os_is_avg = icmp ne i32 %os_avg_bit, 0\n\
         \x20 %os_nr_f = uitofp i32 %nranks to float\n\
         \x20 %os_inv_n = fdiv float 1.000000e+00, %os_nr_f\n\
         \x20 %os_is8 = icmp eq i32 %nranks, 8\n\
         \x20 br i1 %os_is8, label %os_rot8, label %os_red_loop\n\
         os_rot8:"
    );
    emit_rotated_ptr8(out, "os", "os_sym8", "sym", Some("%os_slot_off"));
    let _ = writeln!(
        out,
        "  br label %os_red8_loop\n\
         os_red8_loop:\n\
         \x20 %os8_rv = phi i64 [ %os_idx0, %os_rot8 ], [ %os8_rv_next, %os_red8_body ]\n\
         \x20 %os8_rok = icmp ult i64 %os8_rv, %nvec16\n\
         \x20 br i1 %os8_rok, label %os_red8_body, label %os_exit\n\
         os_red8_body:"
    );
    for k in 0..8 {
        let _ = writeln!(
            out,
            "  %os8_pp{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %os_sym8_{k}, i64 %os8_rv\n\
             \x20 %os8_pval{k} = load <4 x i32>, ptr addrspace(1) %os8_pp{k}, align 16, !nontemporal !0"
        );
    }
    let os_sum8 = emit_tree_sum8_vec16(
        out,
        "os8",
        dt,
        [
            "%os8_pval0",
            "%os8_pval1",
            "%os8_pval2",
            "%os8_pval3",
            "%os8_pval4",
            "%os8_pval5",
            "%os8_pval6",
            "%os8_pval7",
        ],
    );
    let os_packed8 = emit_vec16_scale_and_pack(out, "os8_w", dt, &os_sum8, "%os_is_avg", "%os_inv_n");
    let _ = writeln!(
        out,
        "  %os8_outp = getelementptr inbounds <4 x i32>, ptr addrspace(1) %recv_ptr, i64 %os8_rv\n\
         \x20 store <4 x i32> {os_packed8}, ptr addrspace(1) %os8_outp, align 16\n\
         \x20 %os8_rv_next = add i64 %os8_rv, %os_stride64\n\
         \x20 br label %os_red8_loop\n\
         os_red_loop:\n\
         \x20 %os_rv = phi i64 [ %os_idx0, %os_b1_join ], [ %os_rv_next, %os_red_store ]\n\
         \x20 %os_rok = icmp ult i64 %os_rv, %nvec16\n\
         \x20 br i1 %os_rok, label %os_red_peers, label %os_exit\n\
         os_red_peers:\n\
         \x20 %os_rk = phi i32 [ 0, %os_red_loop ], [ %os_rk_next, %os_red_peer_body ]\n\
         \x20 %os_racc = phi {acc_ty} [ zeroinitializer, %os_red_loop ], [ %os_racc_next, %os_red_peer_body ]\n\
         \x20 %os_rmore = icmp ult i32 %os_rk, %nranks\n\
         \x20 br i1 %os_rmore, label %os_red_peer_body, label %os_red_store\n\
         os_red_peer_body:\n\
         \x20 %os_sum_r = add i32 %rank, %os_rk\n\
         \x20 %os_ge = icmp uge i32 %os_sum_r, %nranks\n\
         \x20 %os_wrap = sub i32 %os_sum_r, %nranks\n\
         \x20 %os_peer = select i1 %os_ge, i32 %os_wrap, i32 %os_sum_r\n\
         \x20 %os_psym_b = call ptr addrspace(1) @__amda_sel8(i32 %os_peer, ptr addrspace(1) %sym0, ptr addrspace(1) %sym1, ptr addrspace(1) %sym2, ptr addrspace(1) %sym3, ptr addrspace(1) %sym4, ptr addrspace(1) %sym5, ptr addrspace(1) %sym6, ptr addrspace(1) %sym7)\n\
         \x20 %os_psym_s = getelementptr inbounds i8, ptr addrspace(1) %os_psym_b, i64 %os_slot_off\n\
         \x20 %os_pp = getelementptr inbounds <4 x i32>, ptr addrspace(1) %os_psym_s, i64 %os_rv\n\
         \x20 %os_pval = load <4 x i32>, ptr addrspace(1) %os_pp, align 16, !nontemporal !0"
    );
    emit_vec16_unpack_add_into(out, "os_r", dt, "%os_racc", "%os_pval", "%os_racc_next");
    let _ = writeln!(
        out,
        "  %os_rk_next = add i32 %os_rk, 1\n\
         \x20 br label %os_red_peers\n\
         os_red_store:"
    );
    let packed = emit_vec16_scale_and_pack(out, "os_w", dt, "%os_racc", "%os_is_avg", "%os_inv_n");
    let _ = writeln!(
        out,
        "  %os_outp = getelementptr inbounds <4 x i32>, ptr addrspace(1) %recv_ptr, i64 %os_rv\n\
         \x20 store <4 x i32> {packed}, ptr addrspace(1) %os_outp, align 16\n\
         \x20 %os_rv_next = add i64 %os_rv, %os_stride64\n\
         \x20 br label %os_red_loop\n\
         os_exit:\n\
         \x20 ret void\n\
         }}\n"
    );
}

fn emit_load_stage_chunk(out: &mut String, pfx: &str) {
    let scv_off = NCCL_XGMI_STAGE_PTRS_BYTE_OFF + 64;
    let _ = writeln!(
        out,
        "  %{pfx}_scv_p = getelementptr inbounds i8, ptr addrspace(1) %{pfx}_my_ctrl, i64 {scv_off}\n\
         \x20 %{pfx}_scv = load volatile i64, ptr addrspace(1) %{pfx}_scv_p, align 8\n\
         \x20 %{pfx}_has_stage = icmp ne i64 %{pfx}_scv, 0"
    );
}

fn emit_load_stage_ptrs(out: &mut String, pfx: &str, arr_pfx: &str) {
    for k in 0..8 {
        let off = NCCL_XGMI_STAGE_PTRS_BYTE_OFF + k * 8;
        let _ = writeln!(
            out,
            "  %{pfx}_stp{k} = getelementptr inbounds i8, ptr addrspace(1) %{pfx}_my_ctrl, i64 {off}\n\
             \x20 %{arr_pfx}{k} = load volatile ptr addrspace(1), ptr addrspace(1) %{pfx}_stp{k}, align 8"
        );
    }
}

fn emit_ag8_push_loop(out: &mut String, pfx: &str, skip_self: bool) {
    let tag = if skip_self { "ag8_ip" } else { "ag8_oop" };
    let emit_stores = |out: &mut String, sfx: &str, val: &str, idx: &str| {
        if !skip_self {
            let _ = writeln!(
                out,
                "  %{tag}_{sfx}_dp0 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ag8_d_0, i64 {idx}\n\
                 \x20 store <4 x i32> {val}, ptr addrspace(1) %{tag}_{sfx}_dp0, align 16"
            );
        }
        for k in 1..8 {
            let _ = writeln!(
                out,
                "  %{tag}_{sfx}_dp{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ag8_d_{k}, i64 {idx}\n\
                 \x20 store <4 x i32> {val}, ptr addrspace(1) %{tag}_{sfx}_dp{k}, align 16, !nontemporal !0"
            );
        }
    };
    let _ = writeln!(
        out,
        "{tag}_loop2:\n\
         \x20 %{tag}_v = phi i64 [ %ag_v0, %{pfx}_push8_setup ], [ %{tag}_v_next, %{tag}_body2 ]\n\
         \x20 %{tag}_ok2 = icmp ult i64 %{tag}_v, %ag8_lim2\n\
         \x20 br i1 %{tag}_ok2, label %{tag}_body2, label %{tag}_tail\n\
         {tag}_body2:\n\
         \x20 %{tag}_v1 = add i64 %{tag}_v, %ag_stride64\n\
         \x20 %{tag}_sp0 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ag8_mysend, i64 %{tag}_v\n\
         \x20 %{tag}_sp1 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ag8_mysend, i64 %{tag}_v1\n\
         \x20 %{tag}_val0 = load <4 x i32>, ptr addrspace(1) %{tag}_sp0, align 16\n\
         \x20 %{tag}_val1 = load <4 x i32>, ptr addrspace(1) %{tag}_sp1, align 16"
    );
    emit_stores(out, "a", &format!("%{tag}_val0"), &format!("%{tag}_v"));
    emit_stores(out, "b", &format!("%{tag}_val1"), &format!("%{tag}_v1"));
    let _ = writeln!(
        out,
        "  %{tag}_v_next = add i64 %{tag}_v, %ag8_s2\n\
         \x20 br label %{tag}_loop2\n\
         {tag}_tail:\n\
         \x20 %{tag}_tok = icmp ult i64 %{tag}_v, %slice_vec16\n\
         \x20 br i1 %{tag}_tok, label %{tag}_tbody, label %ag_exit\n\
         {tag}_tbody:\n\
         \x20 %{tag}_tsp = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ag8_mysend, i64 %{tag}_v\n\
         \x20 %{tag}_tval = load <4 x i32>, ptr addrspace(1) %{tag}_tsp, align 16"
    );
    emit_stores(out, "t", &format!("%{tag}_tval"), &format!("%{tag}_v"));
    let _ = writeln!(out, "  br label %ag_exit");
}

fn emit_twoshot_kernel(out: &mut String, dt: ElemDtype) {
    let kname = format!("amda_nccl_xgmi_twoshot_{}", dt.suffix());
    let send_sig = emit_peer_args_sig("send");
    let recv_sig = emit_peer_args_sig("recv");
    let ctrl_sig = emit_ctrl_args_sig();
    let acc_ty = acc_vec_ty(dt);

    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         {send_sig}, {recv_sig}, {ctrl_sig}, \
         i32 %rank, i32 %nranks, i64 %nvec16, i32 %op_flags) #0 {{\n\
         entry:"
    );
    emit_epoch_prologue(out, "ts", CTRL_TS_EPOCH_BASE);
    emit_xgmi_wg_barrier_uncached(out, "ts", "b1", CTRL_TS_FLAG1_BASE, "%ts_epoch", true);
    let _ = writeln!(
        out,
        "  %ts_nr64 = zext i32 %nranks to i64\n\
         \x20 %ts_r64 = zext i32 %rank to i64\n\
         \x20 %ts_chunk = udiv i64 %nvec16, %ts_nr64\n\
         \x20 %ts_start = mul i64 %ts_r64, %ts_chunk\n\
         \x20 %ts_r1 = add i32 %rank, 1\n\
         \x20 %ts_is_last = icmp eq i32 %ts_r1, %nranks\n\
         \x20 %ts_next_s = add i64 %ts_start, %ts_chunk\n\
         \x20 %ts_end = select i1 %ts_is_last, i64 %nvec16, i64 %ts_next_s"
    );
    emit_grid_stride32(out, "ts", "%ts_stride32");
    emit_load_stage_chunk(out, "ts");
    let _ = writeln!(
        out,
        "  %ts_stride64 = zext i32 %ts_stride32 to i64\n\
         \x20 %ts_base32 = shl i32 %ts_wg, 8\n\
         \x20 %ts_gtid32 = add i32 %ts_base32, %ts_tid\n\
         \x20 %ts_gtid64 = zext i32 %ts_gtid32 to i64\n\
         \x20 %ts_v0 = add i64 %ts_start, %ts_gtid64\n\
         \x20 %ts_avg_bit = and i32 %op_flags, 1\n\
         \x20 %ts_is_avg = icmp ne i32 %ts_avg_bit, 0\n\
         \x20 %ts_m1_bit = and i32 %op_flags, 2\n\
         \x20 %ts_is_mode1 = icmp ne i32 %ts_m1_bit, 0\n\
         \x20 %ts_is8 = icmp eq i32 %nranks, 8\n\
         \x20 %ts_nr_f = uitofp i32 %nranks to float\n\
         \x20 %ts_inv_n = fdiv float 1.000000e+00, %ts_nr_f\n\
         \x20 br i1 %ts_is_mode1, label %ts_m1_p1, label %ts_m0_push_chk\n\
         ts_m0_push_chk:\n\
         \x20 %ts_use_push8 = and i1 %ts_is8, %ts_has_stage\n\
         \x20 br i1 %ts_use_push8, label %ts_p8_setup, label %ts_m0_chk\n\
         ts_p8_setup:"
    );
    emit_load_stage_ptrs(out, "ts", "ts_stg");
    let _ = writeln!(
        out,
        "  %ts_p8_mysend = call ptr addrspace(1) @__amda_sel8(i32 %rank, ptr addrspace(1) %send0, ptr addrspace(1) %send1, ptr addrspace(1) %send2, ptr addrspace(1) %send3, ptr addrspace(1) %send4, ptr addrspace(1) %send5, ptr addrspace(1) %send6, ptr addrspace(1) %send7)"
    );
    emit_rotated_ptr8(out, "tsp8", "tsp8_s", "send", None);
    emit_rotated_ptr8(out, "tsp8", "tsp8_r", "recv", None);
    emit_rotated_ptr8(out, "tsp8", "tsp8_st", "ts_stg", None);
    let _ = writeln!(
        out,
        "  %ts_p8_slot_stride = shl i64 %ts_scv, 3\n\
         \x20 %ts_p8_7chunk = mul i64 %ts_chunk, 7\n\
         \x20 %ts_p8_last_slice = sub i64 %nvec16, %ts_p8_7chunk\n\
         \x20 %ts_p8_my_slice = sub i64 %ts_end, %ts_start\n\
         \x20 %ts_p8_mep_off = add i32 %ts_wg, {CTRL_TS_MID_EP_BASE}\n\
         \x20 %ts_p8_mep_off64 = zext i32 %ts_p8_mep_off to i64\n\
         \x20 %ts_p8_mep_ptr = getelementptr inbounds i32, ptr addrspace(1) %ts_my_ctrl, i64 %ts_p8_mep_off64\n\
         \x20 %ts_p8_mep0 = load volatile i32, ptr addrspace(1) %ts_p8_mep_ptr, align 4\n\
         \x20 %ts_p8_exact8 = icmp eq i64 %ts_p8_last_slice, %ts_chunk\n\
         \x20 br label %ts_p8_cloop\n\
         ts_p8_cloop:\n\
         \x20 %ts_p8_off = phi i64 [ 0, %ts_p8_setup ], [ %ts_p8_off_next, %ts_p8_p2_done ]\n\
         \x20 %ts_p8_cep = phi i32 [ %ts_p8_mep0, %ts_p8_setup ], [ %ts_p8_cep_next, %ts_p8_p2_done ]\n\
         \x20 %ts_p8_cidx = phi i32 [ 0, %ts_p8_setup ], [ %ts_p8_cidx_next, %ts_p8_p2_done ]\n\
         \x20 %ts_p8_cmore = icmp ult i64 %ts_p8_off, %ts_p8_last_slice\n\
         \x20 br i1 %ts_p8_cmore, label %ts_p8_cbody, label %ts_p8_done\n\
         ts_p8_cbody:\n\
         \x20 %ts_p8_cep_next = add i32 %ts_p8_cep, 1\n\
         \x20 %ts_p8_slot = and i32 %ts_p8_cidx, 1\n\
         \x20 %ts_p8_slot64 = zext i32 %ts_p8_slot to i64\n\
         \x20 %ts_p8_slot_off = mul i64 %ts_p8_slot64, %ts_p8_slot_stride\n\
         \x20 %ts_p8_dst_off = add i64 %ts_p8_slot_off, %ts_r64\n"
    );
    // Fix `%ts_p8_dst_off`: peer staging writes go to `stage[pk] + slot_off + rank * scv`! Let's fix that expression cleanly right here.
    let fix_tail = "  %ts_p8_dst_off = add i64 %ts_p8_slot_off, %ts_r64\n";
    out.truncate(out.len() - fix_tail.len());
    let _ = writeln!(
        out,
        "  %ts_p8_rk_off = mul i64 %ts_r64, %ts_scv\n\
         \x20 %ts_p8_dst_off = add i64 %ts_p8_slot_off, %ts_p8_rk_off\n\
         \x20 %ts_p8_off_end = add i64 %ts_p8_off, %ts_scv\n\
         \x20 %ts_p8_unif = icmp ule i64 %ts_p8_off_end, %ts_chunk\n\
         \x20 %ts_p8_fast = or i1 %ts_p8_unif, %ts_p8_exact8\n\
         \x20 br i1 %ts_p8_fast, label %ts_p8_p1f_init, label %ts_p8_p1t_init"
    );
    // Phase 1 fast (all 7 peers have identical len = min(scv, last_slice - off)):
    let _ = writeln!(
        out,
        "ts_p8_p1f_init:\n\
         \x20 %ts_p8_frem = sub i64 %ts_p8_last_slice, %ts_p8_off\n\
         \x20 %ts_p8_flt = icmp ult i64 %ts_p8_frem, %ts_scv\n\
         \x20 %ts_p8_flen = select i1 %ts_p8_flt, i64 %ts_p8_frem, i64 %ts_scv"
    );
    for k in 1..8 {
        let _ = writeln!(
            out,
            "  %ts_p8_pk_off{k} = mul i32 %tsp8_rot_idx_tsp8_st_{k}, 1\n\
             \x20 %ts_p8_pk64_{k} = zext i32 %tsp8_rot_idx_tsp8_st_{k} to i64\n\
             \x20 %ts_p8_ps_{k} = mul i64 %ts_p8_pk64_{k}, %ts_chunk\n\
             \x20 %ts_p8_ps_off_{k} = add i64 %ts_p8_ps_{k}, %ts_p8_off\n\
             \x20 %ts_p8_fsrc_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts_p8_mysend, i64 %ts_p8_ps_off_{k}\n\
             \x20 %ts_p8_fdst_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %tsp8_st_{k}, i64 %ts_p8_dst_off"
        );
    }
    let _ = writeln!(
        out,
        "  %ts_p8_has2 = icmp ugt i64 %ts_p8_flen, %ts_stride64\n\
         \x20 %ts_p8_d2 = sub i64 %ts_p8_flen, %ts_stride64\n\
         \x20 %ts_p8_lim2 = select i1 %ts_p8_has2, i64 %ts_p8_d2, i64 0\n\
         \x20 %ts_p8_s2 = shl i64 %ts_stride64, 1\n\
         \x20 br label %ts_p8_p1f_loop2\n\
         ts_p8_p1f_loop2:\n\
         \x20 %ts_p8_fi = phi i64 [ %ts_gtid64, %ts_p8_p1f_init ], [ %ts_p8_fi_next, %ts_p8_p1f_body2 ]\n\
         \x20 %ts_p8_fok2 = icmp ult i64 %ts_p8_fi, %ts_p8_lim2\n\
         \x20 br i1 %ts_p8_fok2, label %ts_p8_p1f_body2, label %ts_p8_p1f_tail\n\
         ts_p8_p1f_body2:\n\
         \x20 %ts_p8_fi1 = add i64 %ts_p8_fi, %ts_stride64"
    );
    for k in 1..8 {
        let _ = writeln!(
            out,
            "  %ts_p8_sa_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts_p8_fsrc_{k}, i64 %ts_p8_fi\n\
             \x20 %ts_p8_sb_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts_p8_fsrc_{k}, i64 %ts_p8_fi1\n\
             \x20 %ts_p8_va_{k} = load <4 x i32>, ptr addrspace(1) %ts_p8_sa_{k}, align 16\n\
             \x20 %ts_p8_vb_{k} = load <4 x i32>, ptr addrspace(1) %ts_p8_sb_{k}, align 16\n\
             \x20 %ts_p8_da_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts_p8_fdst_{k}, i64 %ts_p8_fi\n\
             \x20 %ts_p8_db_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts_p8_fdst_{k}, i64 %ts_p8_fi1\n\
             \x20 store <4 x i32> %ts_p8_va_{k}, ptr addrspace(1) %ts_p8_da_{k}, align 16, !nontemporal !0\n\
             \x20 store <4 x i32> %ts_p8_vb_{k}, ptr addrspace(1) %ts_p8_db_{k}, align 16, !nontemporal !0"
        );
    }
    let _ = writeln!(
        out,
        "  %ts_p8_fi_next = add i64 %ts_p8_fi, %ts_p8_s2\n\
         \x20 br label %ts_p8_p1f_loop2\n\
         ts_p8_p1f_tail:\n\
         \x20 %ts_p8_ftok = icmp ult i64 %ts_p8_fi, %ts_p8_flen\n\
         \x20 br i1 %ts_p8_ftok, label %ts_p8_p1f_tbody, label %ts_p8_mid\n\
         ts_p8_p1f_tbody:"
    );
    for k in 1..8 {
        let _ = writeln!(
            out,
            "  %ts_p8_tsa_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts_p8_fsrc_{k}, i64 %ts_p8_fi\n\
             \x20 %ts_p8_tva_{k} = load <4 x i32>, ptr addrspace(1) %ts_p8_tsa_{k}, align 16\n\
             \x20 %ts_p8_tda_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts_p8_fdst_{k}, i64 %ts_p8_fi\n\
             \x20 store <4 x i32> %ts_p8_tva_{k}, ptr addrspace(1) %ts_p8_tda_{k}, align 16, !nontemporal !0"
        );
    }
    let _ = writeln!(out, "  br label %ts_p8_mid");

    // Phase 1 tail-safe path (when nvec16 % 8 != 0 on final chunk): push each peer 1..7 with its exact slice bound.
    let _ = writeln!(
        out,
        "ts_p8_p1t_init:\n\
         \x20 br label %ts_p8_p1t_k\n\
         ts_p8_p1t_k:\n\
         \x20 %ts_p8_tk = phi i32 [ 1, %ts_p8_p1t_init ], [ %ts_p8_tk_next, %ts_p8_p1t_kdone ]\n\
         \x20 %ts_p8_tkmore = icmp ult i32 %ts_p8_tk, 8\n\
         \x20 br i1 %ts_p8_tkmore, label %ts_p8_p1t_kinit, label %ts_p8_mid\n\
         ts_p8_p1t_kinit:\n\
         \x20 %ts_p8_tp_raw = add i32 %rank, %ts_p8_tk\n\
         \x20 %ts_p8_tp = and i32 %ts_p8_tp_raw, 7\n\
         \x20 %ts_p8_tp64 = zext i32 %ts_p8_tp to i64\n\
         \x20 %ts_p8_tps = mul i64 %ts_p8_tp64, %ts_chunk\n\
         \x20 %ts_p8_tp_is7 = icmp eq i32 %ts_p8_tp, 7\n\
         \x20 %ts_p8_tp_slice = select i1 %ts_p8_tp_is7, i64 %ts_p8_last_slice, i64 %ts_chunk\n\
         \x20 %ts_p8_tpg = icmp ugt i64 %ts_p8_tp_slice, %ts_p8_off\n\
         \x20 %ts_p8_tsub = sub i64 %ts_p8_tp_slice, %ts_p8_off\n\
         \x20 %ts_p8_trem = select i1 %ts_p8_tpg, i64 %ts_p8_tsub, i64 0\n\
         \x20 %ts_p8_tlt = icmp ult i64 %ts_p8_trem, %ts_scv\n\
         \x20 %ts_p8_tlen = select i1 %ts_p8_tlt, i64 %ts_p8_trem, i64 %ts_scv\n\
         \x20 %ts_p8_ts_off = add i64 %ts_p8_tps, %ts_p8_off\n\
         \x20 %ts_p8_tsrc = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts_p8_mysend, i64 %ts_p8_ts_off\n\
         \x20 %ts_p8_tdst_b = call ptr addrspace(1) @__amda_sel8(i32 %ts_p8_tp, ptr addrspace(1) %ts_stg0, ptr addrspace(1) %ts_stg1, ptr addrspace(1) %ts_stg2, ptr addrspace(1) %ts_stg3, ptr addrspace(1) %ts_stg4, ptr addrspace(1) %ts_stg5, ptr addrspace(1) %ts_stg6, ptr addrspace(1) %ts_stg7)\n\
         \x20 %ts_p8_tdst = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts_p8_tdst_b, i64 %ts_p8_dst_off\n\
         \x20 br label %ts_p8_p1t_vloop\n\
         ts_p8_p1t_vloop:\n\
         \x20 %ts_p8_ti = phi i64 [ %ts_gtid64, %ts_p8_p1t_kinit ], [ %ts_p8_ti_next, %ts_p8_p1t_vbody ]\n\
         \x20 %ts_p8_tvok = icmp ult i64 %ts_p8_ti, %ts_p8_tlen\n\
         \x20 br i1 %ts_p8_tvok, label %ts_p8_p1t_vbody, label %ts_p8_p1t_kdone\n\
         ts_p8_p1t_vbody:\n\
         \x20 %ts_p8_tsp = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts_p8_tsrc, i64 %ts_p8_ti\n\
         \x20 %ts_p8_tdp = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts_p8_tdst, i64 %ts_p8_ti\n\
         \x20 %ts_p8_tv = load <4 x i32>, ptr addrspace(1) %ts_p8_tsp, align 16\n\
         \x20 store <4 x i32> %ts_p8_tv, ptr addrspace(1) %ts_p8_tdp, align 16, !nontemporal !0\n\
         \x20 %ts_p8_ti_next = add i64 %ts_p8_ti, %ts_stride64\n\
         \x20 br label %ts_p8_p1t_vloop\n\
         ts_p8_p1t_kdone:\n\
         \x20 %ts_p8_tk_next = add i32 %ts_p8_tk, 1\n\
         \x20 br label %ts_p8_p1t_k\n\
         ts_p8_mid:"
    );
    emit_xgmi_wg_barrier(
        out,
        "ts",
        "p8mid",
        CTRL_TS_MID_BASE,
        "%ts_p8_cep_next",
        true,
    );
    let _ = writeln!(
        out,
        "  %ts_p8_myg = icmp ugt i64 %ts_p8_my_slice, %ts_p8_off\n\
         \x20 %ts_p8_mysub = sub i64 %ts_p8_my_slice, %ts_p8_off\n\
         \x20 %ts_p8_myrem = select i1 %ts_p8_myg, i64 %ts_p8_mysub, i64 0\n\
         \x20 %ts_p8_mylt = icmp ult i64 %ts_p8_myrem, %ts_scv\n\
         \x20 %ts_p8_mylen = select i1 %ts_p8_mylt, i64 %ts_p8_myrem, i64 %ts_scv\n\
         \x20 %ts_p8_my_off = add i64 %ts_start, %ts_p8_off\n\
         \x20 %ts_p8_lsrc0 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts_p8_mysend, i64 %ts_p8_my_off"
    );
    for k in 1..8 {
        let _ = writeln!(
            out,
            "  %ts_p8_lpk_{k} = zext i32 %tsp8_rot_idx_tsp8_st_{k} to i64\n\
             \x20 %ts_p8_lpoff_{k} = mul i64 %ts_p8_lpk_{k}, %ts_scv\n\
             \x20 %ts_p8_lsoff_{k} = add i64 %ts_p8_slot_off, %ts_p8_lpoff_{k}\n\
             \x20 %ts_p8_lsrc{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %tsp8_st_0, i64 %ts_p8_lsoff_{k}"
        );
    }
    for k in 0..8 {
        let _ = writeln!(
            out,
            "  %ts_p8_bdst{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %tsp8_r_{k}, i64 %ts_p8_my_off"
        );
    }
    let _ = writeln!(
        out,
        "  %ts_p8_p2has2 = icmp ugt i64 %ts_p8_mylen, %ts_stride64\n\
         \x20 %ts_p8_p2d2 = sub i64 %ts_p8_mylen, %ts_stride64\n\
         \x20 %ts_p8_p2lim2 = select i1 %ts_p8_p2has2, i64 %ts_p8_p2d2, i64 0\n\
         \x20 %ts_p8_p2s2 = shl i64 %ts_stride64, 1\n\
         \x20 br label %ts_p8_p2_loop2\n\
         ts_p8_p2_loop2:\n\
         \x20 %ts_p8_p2i = phi i64 [ %ts_gtid64, %ts_p8mid_join ], [ %ts_p8_p2i_next, %ts_p8_p2_body2 ]\n\
         \x20 %ts_p8_p2ok2 = icmp ult i64 %ts_p8_p2i, %ts_p8_p2lim2\n\
         \x20 br i1 %ts_p8_p2ok2, label %ts_p8_p2_body2, label %ts_p8_p2_tail\n\
         ts_p8_p2_body2:\n\
         \x20 %ts_p8_p2i1 = add i64 %ts_p8_p2i, %ts_stride64"
    );
    for (sfx, ivar) in [("a", "%ts_p8_p2i"), ("b", "%ts_p8_p2i1")] {
        for k in 0..8 {
            let _ = writeln!(
                out,
                "  %ts_p8_lp_{sfx}_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts_p8_lsrc{k}, i64 {ivar}\n\
                 \x20 %ts_p8_lv_{sfx}_{k} = load <4 x i32>, ptr addrspace(1) %ts_p8_lp_{sfx}_{k}, align 16"
            );
        }
        let sum = emit_tree_sum8_vec16(
            out,
            &format!("ts_p8_{sfx}"),
            dt,
            [
                &format!("%ts_p8_lv_{sfx}_0"),
                &format!("%ts_p8_lv_{sfx}_1"),
                &format!("%ts_p8_lv_{sfx}_2"),
                &format!("%ts_p8_lv_{sfx}_3"),
                &format!("%ts_p8_lv_{sfx}_4"),
                &format!("%ts_p8_lv_{sfx}_5"),
                &format!("%ts_p8_lv_{sfx}_6"),
                &format!("%ts_p8_lv_{sfx}_7"),
            ],
        );
        let packed = emit_vec16_scale_and_pack(
            out,
            &format!("ts_p8_p_{sfx}"),
            dt,
            &sum,
            "%ts_is_avg",
            "%ts_inv_n",
        );
        let _ = writeln!(
            out,
            "  %ts_p8_brp_{sfx}_0 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts_p8_bdst0, i64 {ivar}\n\
             \x20 store <4 x i32> {packed}, ptr addrspace(1) %ts_p8_brp_{sfx}_0, align 16"
        );
        for k in 1..8 {
            let _ = writeln!(
                out,
                "  %ts_p8_brp_{sfx}_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts_p8_bdst{k}, i64 {ivar}\n\
                 \x20 store <4 x i32> {packed}, ptr addrspace(1) %ts_p8_brp_{sfx}_{k}, align 16, !nontemporal !0"
            );
        }
    }
    let _ = writeln!(
        out,
        "  %ts_p8_p2i_next = add i64 %ts_p8_p2i, %ts_p8_p2s2\n\
         \x20 br label %ts_p8_p2_loop2\n\
         ts_p8_p2_tail:\n\
         \x20 %ts_p8_p2tok = icmp ult i64 %ts_p8_p2i, %ts_p8_mylen\n\
         \x20 br i1 %ts_p8_p2tok, label %ts_p8_p2_tbody, label %ts_p8_p2_done\n\
         ts_p8_p2_tbody:"
    );
    for k in 0..8 {
        let _ = writeln!(
            out,
            "  %ts_p8_tlp_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts_p8_lsrc{k}, i64 %ts_p8_p2i\n\
             \x20 %ts_p8_tlv_{k} = load <4 x i32>, ptr addrspace(1) %ts_p8_tlp_{k}, align 16"
        );
    }
    let tsum = emit_tree_sum8_vec16(
        out,
        "ts_p8_t",
        dt,
        [
            "%ts_p8_tlv_0",
            "%ts_p8_tlv_1",
            "%ts_p8_tlv_2",
            "%ts_p8_tlv_3",
            "%ts_p8_tlv_4",
            "%ts_p8_tlv_5",
            "%ts_p8_tlv_6",
            "%ts_p8_tlv_7",
        ],
    );
    let tpacked = emit_vec16_scale_and_pack(out, "ts_p8_tp", dt, &tsum, "%ts_is_avg", "%ts_inv_n");
    let _ = writeln!(
        out,
        "  %ts_p8_tbrp_0 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts_p8_bdst0, i64 %ts_p8_p2i\n\
         \x20 store <4 x i32> {tpacked}, ptr addrspace(1) %ts_p8_tbrp_0, align 16"
    );
    for k in 1..8 {
        let _ = writeln!(
            out,
            "  %ts_p8_tbrp_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts_p8_bdst{k}, i64 %ts_p8_p2i\n\
             \x20 store <4 x i32> {tpacked}, ptr addrspace(1) %ts_p8_tbrp_{k}, align 16, !nontemporal !0"
        );
    }
    let _ = writeln!(
        out,
        "  br label %ts_p8_p2_done\n\
         ts_p8_p2_done:\n\
         \x20 %ts_p8_off_next = add i64 %ts_p8_off, %ts_scv\n\
         \x20 %ts_p8_cidx_next = add i32 %ts_p8_cidx, 1\n\
         \x20 br label %ts_p8_cloop\n\
         ts_p8_done:\n\
         \x20 %ts_p8_ist0 = icmp eq i32 %ts_tid, 0\n\
         \x20 br i1 %ts_p8_ist0, label %ts_p8_save_ep, label %ts_exit\n\
         ts_p8_save_ep:\n\
         \x20 store volatile i32 %ts_p8_cep, ptr addrspace(1) %ts_p8_mep_ptr, align 4\n\
         \x20 br label %ts_exit\n\
         ts_m0_chk:\n\
         \x20 br i1 %ts_is8, label %ts_m0_8setup, label %ts_m0_loop\n\
         ts_m0_8setup:"
    );
    emit_rotated_ptr8(out, "ts0_s", "ts0_s8", "send", None);
    emit_rotated_ptr8(out, "ts0_r", "ts0_r8", "recv", None);
    let _ = writeln!(
        out,
        "  br label %ts_m0_8loop\n\
         ts_m0_8loop:\n\
         \x20 %ts0_8v = phi i64 [ %ts_v0, %ts_m0_8setup ], [ %ts0_8v_next, %ts_m0_8body ]\n\
         \x20 %ts0_8ok = icmp ult i64 %ts0_8v, %ts_end\n\
         \x20 br i1 %ts0_8ok, label %ts_m0_8body, label %ts_exit\n\
         ts_m0_8body:"
    );
    for k in 0..8 {
        let _ = writeln!(
            out,
            "  %ts0_8sp{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts0_s8_{k}, i64 %ts0_8v\n\
             \x20 %ts0_8sv{k} = load <4 x i32>, ptr addrspace(1) %ts0_8sp{k}, align 16, !nontemporal !0"
        );
    }
    let ts0_sum8 = emit_tree_sum8_vec16(
        out,
        "ts0_8",
        dt,
        [
            "%ts0_8sv0",
            "%ts0_8sv1",
            "%ts0_8sv2",
            "%ts0_8sv3",
            "%ts0_8sv4",
            "%ts0_8sv5",
            "%ts0_8sv6",
            "%ts0_8sv7",
        ],
    );
    let ts0_packed8 = emit_vec16_scale_and_pack(out, "ts0_8p", dt, &ts0_sum8, "%ts_is_avg", "%ts_inv_n");
    for k in 0..8 {
        let _ = writeln!(
            out,
            "  %ts0_8rp{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts0_r8_{k}, i64 %ts0_8v\n\
             \x20 store <4 x i32> {ts0_packed8}, ptr addrspace(1) %ts0_8rp{k}, align 16, !nontemporal !0"
        );
    }
    let _ = writeln!(
        out,
        "  %ts0_8v_next = add i64 %ts0_8v, %ts_stride64\n\
         \x20 br label %ts_m0_8loop\n\
         ts_m0_loop:\n\
         \x20 %ts0_v = phi i64 [ %ts_v0, %ts_m0_chk ], [ %ts0_v_next, %ts0_w_done ]\n\
         \x20 %ts0_ok = icmp ult i64 %ts0_v, %ts_end\n\
         \x20 br i1 %ts0_ok, label %ts0_red, label %ts_exit\n\
         ts0_red:\n\
         \x20 br label %ts0_red_loop\n\
         ts0_red_loop:\n\
         \x20 %ts0_k = phi i32 [ 0, %ts0_red ], [ %ts0_k_next, %ts0_red_body ]\n\
         \x20 %ts0_acc = phi {acc_ty} [ zeroinitializer, %ts0_red ], [ %ts0_acc_next, %ts0_red_body ]\n\
         \x20 %ts0_rmore = icmp ult i32 %ts0_k, %nranks\n\
         \x20 br i1 %ts0_rmore, label %ts0_red_body, label %ts0_pack\n\
         ts0_red_body:\n\
         \x20 %ts0_sum = add i32 %rank, %ts0_k\n\
         \x20 %ts0_ge = icmp uge i32 %ts0_sum, %nranks\n\
         \x20 %ts0_wrap = sub i32 %ts0_sum, %nranks\n\
         \x20 %ts0_peer = select i1 %ts0_ge, i32 %ts0_wrap, i32 %ts0_sum\n\
         \x20 %ts0_sbase = call ptr addrspace(1) @__amda_sel8(i32 %ts0_peer, ptr addrspace(1) %send0, ptr addrspace(1) %send1, ptr addrspace(1) %send2, ptr addrspace(1) %send3, ptr addrspace(1) %send4, ptr addrspace(1) %send5, ptr addrspace(1) %send6, ptr addrspace(1) %send7)\n\
         \x20 %ts0_sp = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts0_sbase, i64 %ts0_v\n\
         \x20 %ts0_sval = load <4 x i32>, ptr addrspace(1) %ts0_sp, align 16, !nontemporal !0"
    );
    emit_vec16_unpack_add_into(out, "ts0_u", dt, "%ts0_acc", "%ts0_sval", "%ts0_acc_next");
    let _ = writeln!(
        out,
        "  %ts0_k_next = add i32 %ts0_k, 1\n\
         \x20 br label %ts0_red_loop\n\
         ts0_pack:"
    );
    let packed0 = emit_vec16_scale_and_pack(out, "ts0_p", dt, "%ts0_acc", "%ts_is_avg", "%ts_inv_n");
    let _ = writeln!(
        out,
        "  br label %ts0_w_loop\n\
         ts0_w_loop:\n\
         \x20 %ts0_wk = phi i32 [ 0, %ts0_pack ], [ %ts0_wk_next, %ts0_w_body ]\n\
         \x20 %ts0_wmore = icmp ult i32 %ts0_wk, %nranks\n\
         \x20 br i1 %ts0_wmore, label %ts0_w_body, label %ts0_w_done\n\
         ts0_w_body:\n\
         \x20 %ts0_wsum = add i32 %rank, %ts0_wk\n\
         \x20 %ts0_wge = icmp uge i32 %ts0_wsum, %nranks\n\
         \x20 %ts0_wwrap = sub i32 %ts0_wsum, %nranks\n\
         \x20 %ts0_wpeer = select i1 %ts0_wge, i32 %ts0_wwrap, i32 %ts0_wsum\n\
         \x20 %ts0_rbase = call ptr addrspace(1) @__amda_sel8(i32 %ts0_wpeer, ptr addrspace(1) %recv0, ptr addrspace(1) %recv1, ptr addrspace(1) %recv2, ptr addrspace(1) %recv3, ptr addrspace(1) %recv4, ptr addrspace(1) %recv5, ptr addrspace(1) %recv6, ptr addrspace(1) %recv7)\n\
         \x20 %ts0_rp = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts0_rbase, i64 %ts0_v\n\
         \x20 store <4 x i32> {packed0}, ptr addrspace(1) %ts0_rp, align 16, !nontemporal !0\n\
         \x20 %ts0_wk_next = add i32 %ts0_wk, 1\n\
         \x20 br label %ts0_w_loop\n\
         ts0_w_done:\n\
         \x20 %ts0_v_next = add i64 %ts0_v, %ts_stride64\n\
         \x20 br label %ts_m0_loop\n\
         ts_m1_p1:\n\
         \x20 %ts1_myr = call ptr addrspace(1) @__amda_sel8(i32 %rank, ptr addrspace(1) %recv0, ptr addrspace(1) %recv1, ptr addrspace(1) %recv2, ptr addrspace(1) %recv3, ptr addrspace(1) %recv4, ptr addrspace(1) %recv5, ptr addrspace(1) %recv6, ptr addrspace(1) %recv7)\n\
         \x20 br i1 %ts_is8, label %ts1_rs8_setup, label %ts1_rs_loop\n\
         ts1_rs8_setup:"
    );
    emit_rotated_ptr8(out, "ts1_s", "ts1_s8", "send", None);
    let _ = writeln!(
        out,
        "  br label %ts1_rs8_loop\n\
         ts1_rs8_loop:\n\
         \x20 %ts1_8v = phi i64 [ %ts_v0, %ts1_rs8_setup ], [ %ts1_8v_next, %ts1_rs8_body ]\n\
         \x20 %ts1_8ok = icmp ult i64 %ts1_8v, %ts_end\n\
         \x20 br i1 %ts1_8ok, label %ts1_rs8_body, label %ts1_mid\n\
         ts1_rs8_body:"
    );
    for k in 0..8 {
        let _ = writeln!(
            out,
            "  %ts1_8sp{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts1_s8_{k}, i64 %ts1_8v\n\
             \x20 %ts1_8sv{k} = load <4 x i32>, ptr addrspace(1) %ts1_8sp{k}, align 16, !nontemporal !0"
        );
    }
    let ts1_sum8 = emit_tree_sum8_vec16(
        out,
        "ts1_8",
        dt,
        [
            "%ts1_8sv0",
            "%ts1_8sv1",
            "%ts1_8sv2",
            "%ts1_8sv3",
            "%ts1_8sv4",
            "%ts1_8sv5",
            "%ts1_8sv6",
            "%ts1_8sv7",
        ],
    );
    let ts1_packed8 = emit_vec16_scale_and_pack(out, "ts1_8p", dt, &ts1_sum8, "%ts_is_avg", "%ts_inv_n");
    let _ = writeln!(
        out,
        "  %ts1_8rp = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts1_myr, i64 %ts1_8v\n\
         \x20 store <4 x i32> {ts1_packed8}, ptr addrspace(1) %ts1_8rp, align 16\n\
         \x20 %ts1_8v_next = add i64 %ts1_8v, %ts_stride64\n\
         \x20 br label %ts1_rs8_loop\n\
         ts1_rs_loop:\n\
         \x20 %ts1_v = phi i64 [ %ts_v0, %ts_m1_p1 ], [ %ts1_v_next, %ts1_rs_store ]\n\
         \x20 %ts1_ok = icmp ult i64 %ts1_v, %ts_end\n\
         \x20 br i1 %ts1_ok, label %ts1_rs_peers, label %ts1_mid\n\
         ts1_rs_peers:\n\
         \x20 %ts1_k = phi i32 [ 0, %ts1_rs_loop ], [ %ts1_k_next, %ts1_rs_body ]\n\
         \x20 %ts1_acc = phi {acc_ty} [ zeroinitializer, %ts1_rs_loop ], [ %ts1_acc_next, %ts1_rs_body ]\n\
         \x20 %ts1_rmore = icmp ult i32 %ts1_k, %nranks\n\
         \x20 br i1 %ts1_rmore, label %ts1_rs_body, label %ts1_rs_store\n\
         ts1_rs_body:\n\
         \x20 %ts1_sum = add i32 %rank, %ts1_k\n\
         \x20 %ts1_ge = icmp uge i32 %ts1_sum, %nranks\n\
         \x20 %ts1_wrap = sub i32 %ts1_sum, %nranks\n\
         \x20 %ts1_peer = select i1 %ts1_ge, i32 %ts1_wrap, i32 %ts1_sum\n\
         \x20 %ts1_sbase = call ptr addrspace(1) @__amda_sel8(i32 %ts1_peer, ptr addrspace(1) %send0, ptr addrspace(1) %send1, ptr addrspace(1) %send2, ptr addrspace(1) %send3, ptr addrspace(1) %send4, ptr addrspace(1) %send5, ptr addrspace(1) %send6, ptr addrspace(1) %send7)\n\
         \x20 %ts1_sp = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts1_sbase, i64 %ts1_v\n\
         \x20 %ts1_sval = load <4 x i32>, ptr addrspace(1) %ts1_sp, align 16, !nontemporal !0"
    );
    emit_vec16_unpack_add_into(out, "ts1_u", dt, "%ts1_acc", "%ts1_sval", "%ts1_acc_next");
    let _ = writeln!(
        out,
        "  %ts1_k_next = add i32 %ts1_k, 1\n\
         \x20 br label %ts1_rs_peers\n\
         ts1_rs_store:"
    );
    let packed1 = emit_vec16_scale_and_pack(out, "ts1_p", dt, "%ts1_acc", "%ts_is_avg", "%ts_inv_n");
    let _ = writeln!(
        out,
        "  %ts1_rp = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts1_myr, i64 %ts1_v\n\
         \x20 store <4 x i32> {packed1}, ptr addrspace(1) %ts1_rp, align 16\n\
         \x20 %ts1_v_next = add i64 %ts1_v, %ts_stride64\n\
         \x20 br label %ts1_rs_loop\n\
         ts1_mid:"
    );
    emit_xgmi_wg_barrier(out, "ts", "mid", CTRL_TS_MID_BASE, "%ts_epoch", true);
    let _ = writeln!(
        out,
        "  br label %ts1_ag_peers\n\
         ts1_ag_peers:\n\
         \x20 %ts1_ak = phi i32 [ 1, %ts_mid_join ], [ %ts1_ak_next, %ts1_ag_peer_done ]\n\
         \x20 %ts1_amore = icmp ult i32 %ts1_ak, %nranks\n\
         \x20 br i1 %ts1_amore, label %ts1_ag_peer_init, label %ts_exit\n\
         ts1_ag_peer_init:\n\
         \x20 %ts1_asum = add i32 %rank, %ts1_ak\n\
         \x20 %ts1_age = icmp uge i32 %ts1_asum, %nranks\n\
         \x20 %ts1_awrap = sub i32 %ts1_asum, %nranks\n\
         \x20 %ts1_apeer = select i1 %ts1_age, i32 %ts1_awrap, i32 %ts1_asum\n\
         \x20 %ts1_p64 = zext i32 %ts1_apeer to i64\n\
         \x20 %ts1_ps = mul i64 %ts1_p64, %ts_chunk\n\
         \x20 %ts1_p1 = add i32 %ts1_apeer, 1\n\
         \x20 %ts1_plast = icmp eq i32 %ts1_p1, %nranks\n\
         \x20 %ts1_pnext = add i64 %ts1_ps, %ts_chunk\n\
         \x20 %ts1_pe = select i1 %ts1_plast, i64 %nvec16, i64 %ts1_pnext\n\
         \x20 %ts1_prbase = call ptr addrspace(1) @__amda_sel8(i32 %ts1_apeer, ptr addrspace(1) %recv0, ptr addrspace(1) %recv1, ptr addrspace(1) %recv2, ptr addrspace(1) %recv3, ptr addrspace(1) %recv4, ptr addrspace(1) %recv5, ptr addrspace(1) %recv6, ptr addrspace(1) %recv7)\n\
         \x20 %ts1_av0 = add i64 %ts1_ps, %ts_gtid64\n\
         \x20 br label %ts1_ag_vloop\n\
         ts1_ag_vloop:\n\
         \x20 %ts1_av = phi i64 [ %ts1_av0, %ts1_ag_peer_init ], [ %ts1_av_next, %ts1_ag_vbody ]\n\
         \x20 %ts1_avok = icmp ult i64 %ts1_av, %ts1_pe\n\
         \x20 br i1 %ts1_avok, label %ts1_ag_vbody, label %ts1_ag_peer_done\n\
         ts1_ag_vbody:\n\
         \x20 %ts1_asrc = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts1_prbase, i64 %ts1_av\n\
         \x20 %ts1_adst = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ts1_myr, i64 %ts1_av\n\
         \x20 %ts1_aval = load <4 x i32>, ptr addrspace(1) %ts1_asrc, align 16, !nontemporal !0\n\
         \x20 store <4 x i32> %ts1_aval, ptr addrspace(1) %ts1_adst, align 16\n\
         \x20 %ts1_av_next = add i64 %ts1_av, %ts_stride64\n\
         \x20 br label %ts1_ag_vloop\n\
         ts1_ag_peer_done:\n\
         \x20 %ts1_ak_next = add i32 %ts1_ak, 1\n\
         \x20 br label %ts1_ag_peers\n\
         ts_exit:"
    );
    emit_xgmi_wg_barrier(out, "ts", "b2", CTRL_TS_FLAG2_BASE, "%ts_epoch", true);
    out.push_str("  ret void\n}\n\n");
}

fn emit_allgather_b128_kernel(out: &mut String) {
    let send_sig = emit_peer_args_sig("send");
    let recv_sig = emit_peer_args_sig("recv");
    let ctrl_sig = emit_ctrl_args_sig();
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @amda_nccl_xgmi_allgather_b128(\
         {send_sig}, {recv_sig}, {ctrl_sig}, \
         i32 %rank, i32 %nranks, i64 %slice_vec16, i32 %op_flags) #0 {{\n\
         entry:"
    );
    emit_epoch_prologue(out, "ag", CTRL_AG_EPOCH_BASE);
    emit_xgmi_wg_barrier_uncached(out, "ag", "b1", CTRL_AG_FLAG1_BASE, "%ag_epoch", true);
    emit_grid_stride32(out, "ag", "%ag_stride32");
    let _ = writeln!(
        out,
        "  %ag_stride64 = zext i32 %ag_stride32 to i64\n\
         \x20 %ag_base32 = shl i32 %ag_wg, 8\n\
         \x20 %ag_gtid32 = add i32 %ag_base32, %ag_tid\n\
         \x20 %ag_v0 = zext i32 %ag_gtid32 to i64\n\
         \x20 %ag_is8 = icmp eq i32 %nranks, 8\n\
         \x20 br i1 %ag_is8, label %ag_push8_setup, label %ag_peers_setup\n\
         ag_push8_setup:\n\
         \x20 %ag8_mysend = call ptr addrspace(1) @__amda_sel8(i32 %rank, ptr addrspace(1) %send0, ptr addrspace(1) %send1, ptr addrspace(1) %send2, ptr addrspace(1) %send3, ptr addrspace(1) %send4, ptr addrspace(1) %send5, ptr addrspace(1) %send6, ptr addrspace(1) %send7)\n\
         \x20 %ag8_r64 = zext i32 %rank to i64\n\
         \x20 %ag8_soff = mul i64 %ag8_r64, %slice_vec16\n\
         \x20 %ag8_soff_b = shl i64 %ag8_soff, 4"
    );
    emit_rotated_ptr8(out, "ag8", "ag8_d", "recv", Some("%ag8_soff_b"));
    let _ = writeln!(
        out,
        "  %ag8_skip_self = icmp eq ptr addrspace(1) %ag8_mysend, %ag8_d_0\n\
         \x20 %ag8_has2 = icmp ugt i64 %slice_vec16, %ag_stride64\n\
         \x20 %ag8_diff2 = sub i64 %slice_vec16, %ag_stride64\n\
         \x20 %ag8_lim2 = select i1 %ag8_has2, i64 %ag8_diff2, i64 0\n\
         \x20 %ag8_s2 = shl i64 %ag_stride64, 1\n\
         \x20 br i1 %ag8_skip_self, label %ag8_ip_loop2, label %ag8_oop_loop2"
    );
    emit_ag8_push_loop(out, "ag", true);
    emit_ag8_push_loop(out, "ag", false);
    let _ = writeln!(
        out,
        "ag_peers_setup:\n\
         \x20 %ag_myr = call ptr addrspace(1) @__amda_sel8(i32 %rank, ptr addrspace(1) %recv0, ptr addrspace(1) %recv1, ptr addrspace(1) %recv2, ptr addrspace(1) %recv3, ptr addrspace(1) %recv4, ptr addrspace(1) %recv5, ptr addrspace(1) %recv6, ptr addrspace(1) %recv7)\n\
         \x20 br label %ag_peers\n\
         ag_peers:\n\
         \x20 %ag_k = phi i32 [ 0, %ag_peers_setup ], [ %ag_k_next, %ag_peer_done ]\n\
         \x20 %ag_pmore = icmp ult i32 %ag_k, %nranks\n\
         \x20 br i1 %ag_pmore, label %ag_peer_init, label %ag_exit\n\
         ag_peer_init:\n\
         \x20 %ag_sum = add i32 %rank, %ag_k\n\
         \x20 %ag_ge = icmp uge i32 %ag_sum, %nranks\n\
         \x20 %ag_wrap = sub i32 %ag_sum, %nranks\n\
         \x20 %ag_peer = select i1 %ag_ge, i32 %ag_wrap, i32 %ag_sum\n\
         \x20 %ag_sbase = call ptr addrspace(1) @__amda_sel8(i32 %ag_peer, ptr addrspace(1) %send0, ptr addrspace(1) %send1, ptr addrspace(1) %send2, ptr addrspace(1) %send3, ptr addrspace(1) %send4, ptr addrspace(1) %send5, ptr addrspace(1) %send6, ptr addrspace(1) %send7)\n\
         \x20 %ag_p64 = zext i32 %ag_peer to i64\n\
         \x20 %ag_doff = mul i64 %ag_p64, %slice_vec16\n\
         \x20 %ag_dbase = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ag_myr, i64 %ag_doff\n\
         \x20 %ag_same = icmp eq ptr addrspace(1) %ag_sbase, %ag_dbase\n\
         \x20 br i1 %ag_same, label %ag_peer_done, label %ag_vloop\n\
         ag_vloop:\n\
         \x20 %ag_v = phi i64 [ %ag_v0, %ag_peer_init ], [ %ag_v_next, %ag_vbody ]\n\
         \x20 %ag_vok = icmp ult i64 %ag_v, %slice_vec16\n\
         \x20 br i1 %ag_vok, label %ag_vbody, label %ag_peer_done\n\
         ag_vbody:\n\
         \x20 %ag_sp = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ag_sbase, i64 %ag_v\n\
         \x20 %ag_dp = getelementptr inbounds <4 x i32>, ptr addrspace(1) %ag_dbase, i64 %ag_v\n\
         \x20 %ag_val = load <4 x i32>, ptr addrspace(1) %ag_sp, align 16, !nontemporal !0\n\
         \x20 store <4 x i32> %ag_val, ptr addrspace(1) %ag_dp, align 16\n\
         \x20 %ag_v_next = add i64 %ag_v, %ag_stride64\n\
         \x20 br label %ag_vloop\n\
         ag_peer_done:\n\
         \x20 %ag_k_next = add i32 %ag_k, 1\n\
         \x20 br label %ag_peers\n\
         ag_exit:"
    );
    emit_xgmi_wg_barrier(out, "ag", "b2", CTRL_AG_FLAG2_BASE, "%ag_epoch", true);
    out.push_str("  ret void\n}\n\n");
}

fn emit_rs_p8_push_pair(out: &mut String, pfx: &str, idx0: &str, idx1: &str) {
    for k in 1..8 {
        let _ = writeln!(
            out,
            "  %{pfx}_sa_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %{pfx}_psrc_{k}, i64 {idx0}\n\
             \x20 %{pfx}_sb_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %{pfx}_psrc_{k}, i64 {idx1}\n\
             \x20 %{pfx}_va_{k} = load <4 x i32>, ptr addrspace(1) %{pfx}_sa_{k}, align 16\n\
             \x20 %{pfx}_vb_{k} = load <4 x i32>, ptr addrspace(1) %{pfx}_sb_{k}, align 16"
        );
    }
    for k in 1..8 {
        let _ = writeln!(
            out,
            "  %{pfx}_da_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %{pfx}_pdst_{k}, i64 {idx0}\n\
             \x20 %{pfx}_db_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %{pfx}_pdst_{k}, i64 {idx1}\n\
             \x20 store <4 x i32> %{pfx}_va_{k}, ptr addrspace(1) %{pfx}_da_{k}, align 16, !nontemporal !0\n\
             \x20 store <4 x i32> %{pfx}_vb_{k}, ptr addrspace(1) %{pfx}_db_{k}, align 16, !nontemporal !0"
        );
    }
}

fn emit_rs_p8_reduce_pair(out: &mut String, pfx: &str, dt: ElemDtype, idx0: &str, idx1: &str) {
    for (sfx, ivar) in [("a", idx0), ("b", idx1)] {
        let _ = writeln!(
            out,
            "  %{pfx}_lp_{sfx}_0 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %{pfx}_rsrc0, i64 {ivar}\n\
             \x20 %{pfx}_lv_{sfx}_0 = load <4 x i32>, ptr addrspace(1) %{pfx}_lp_{sfx}_0, align 16"
        );
        for k in 1..8 {
            let _ = writeln!(
                out,
                "  %{pfx}_lp_{sfx}_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %{pfx}_rsrc{k}, i64 {ivar}\n\
                 \x20 %{pfx}_lv_{sfx}_{k} = load <4 x i32>, ptr addrspace(1) %{pfx}_lp_{sfx}_{k}, align 16, !nontemporal !0"
            );
        }
        let sum = emit_tree_sum8_vec16(
            out,
            &format!("{pfx}_{sfx}"),
            dt,
            [
                &format!("%{pfx}_lv_{sfx}_0"),
                &format!("%{pfx}_lv_{sfx}_1"),
                &format!("%{pfx}_lv_{sfx}_2"),
                &format!("%{pfx}_lv_{sfx}_3"),
                &format!("%{pfx}_lv_{sfx}_4"),
                &format!("%{pfx}_lv_{sfx}_5"),
                &format!("%{pfx}_lv_{sfx}_6"),
                &format!("%{pfx}_lv_{sfx}_7"),
            ],
        );
        let packed = emit_vec16_scale_and_pack(
            out,
            &format!("{pfx}_p_{sfx}"),
            dt,
            &sum,
            "%rs_is_avg",
            "%rs_inv_n",
        );
        let _ = writeln!(
            out,
            "  %{pfx}_rp_{sfx} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %{pfx}_rdst, i64 {ivar}\n\
             \x20 store <4 x i32> {packed}, ptr addrspace(1) %{pfx}_rp_{sfx}, align 16"
        );
    }
}

fn emit_rs_p8_reduce_chunk(out: &mut String, pfx: &str, dt: ElemDtype, len_reg: &str, next_label: &str) {
    let _ = writeln!(
        out,
        "  %{pfx}_has2 = icmp ugt i64 {len_reg}, %rs_stride64\n\
         \x20 %{pfx}_d2 = sub i64 {len_reg}, %rs_stride64\n\
         \x20 %{pfx}_lim2 = select i1 %{pfx}_has2, i64 %{pfx}_d2, i64 0\n\
         \x20 br label %{pfx}_loop2\n\
         {pfx}_loop2:\n\
         \x20 %{pfx}_i = phi i64 [ %rs_v0, %{pfx}_entry ], [ %{pfx}_i_next, %{pfx}_body2 ]\n\
         \x20 %{pfx}_ok2 = icmp ult i64 %{pfx}_i, %{pfx}_lim2\n\
         \x20 br i1 %{pfx}_ok2, label %{pfx}_body2, label %{pfx}_tail\n\
         {pfx}_body2:\n\
         \x20 %{pfx}_i1 = add i64 %{pfx}_i, %rs_stride64"
    );
    emit_rs_p8_reduce_pair(out, pfx, dt, &format!("%{pfx}_i"), &format!("%{pfx}_i1"));
    let _ = writeln!(
        out,
        "  %{pfx}_i_next = add i64 %{pfx}_i, %rs_s2\n\
         \x20 br label %{pfx}_loop2\n\
         {pfx}_tail:\n\
         \x20 %{pfx}_tok = icmp ult i64 %{pfx}_i, {len_reg}\n\
         \x20 br i1 %{pfx}_tok, label %{pfx}_tbody, label %{next_label}\n\
         {pfx}_tbody:"
    );
    let _ = writeln!(
        out,
        "  %{pfx}_tlp_0 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %{pfx}_rsrc0, i64 %{pfx}_i\n\
         \x20 %{pfx}_tlv_0 = load <4 x i32>, ptr addrspace(1) %{pfx}_tlp_0, align 16"
    );
    for k in 1..8 {
        let _ = writeln!(
            out,
            "  %{pfx}_tlp_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %{pfx}_rsrc{k}, i64 %{pfx}_i\n\
             \x20 %{pfx}_tlv_{k} = load <4 x i32>, ptr addrspace(1) %{pfx}_tlp_{k}, align 16, !nontemporal !0"
        );
    }
    let tsum = emit_tree_sum8_vec16(
        out,
        &format!("{pfx}_t"),
        dt,
        [
            &format!("%{pfx}_tlv_0"),
            &format!("%{pfx}_tlv_1"),
            &format!("%{pfx}_tlv_2"),
            &format!("%{pfx}_tlv_3"),
            &format!("%{pfx}_tlv_4"),
            &format!("%{pfx}_tlv_5"),
            &format!("%{pfx}_tlv_6"),
            &format!("%{pfx}_tlv_7"),
        ],
    );
    let tpacked = emit_vec16_scale_and_pack(out, &format!("{pfx}_tp"), dt, &tsum, "%rs_is_avg", "%rs_inv_n");
    let _ = writeln!(
        out,
        "  %{pfx}_trp = getelementptr inbounds <4 x i32>, ptr addrspace(1) %{pfx}_rdst, i64 %{pfx}_i\n\
         \x20 store <4 x i32> {tpacked}, ptr addrspace(1) %{pfx}_trp, align 16\n\
         \x20 br label %{next_label}"
    );
}

fn emit_reducescatter_kernel(out: &mut String, dt: ElemDtype) {
    let kname = format!("amda_nccl_xgmi_reducescatter_{}", dt.suffix());
    let send_sig = emit_peer_args_sig("send");
    let recv_sig = emit_peer_args_sig("recv");
    let ctrl_sig = emit_ctrl_args_sig();
    let acc_ty = acc_vec_ty(dt);

    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         {send_sig}, {recv_sig}, {ctrl_sig}, \
         i32 %rank, i32 %nranks, i64 %slice_vec16, i32 %op_flags) #0 {{\n\
         entry:"
    );
    emit_epoch_prologue(out, "rs", CTRL_RS_EPOCH_BASE);
    emit_xgmi_wg_barrier_uncached(out, "rs", "b1", CTRL_RS_FLAG1_BASE, "%rs_epoch", true);
    emit_grid_stride32(out, "rs", "%rs_stride32");
    emit_load_stage_chunk(out, "rs");
    let _ = writeln!(
        out,
        "  %rs_stride64 = zext i32 %rs_stride32 to i64\n\
         \x20 %rs_s2 = shl i64 %rs_stride64, 1\n\
         \x20 %rs_base32 = shl i32 %rs_wg, 8\n\
         \x20 %rs_gtid32 = add i32 %rs_base32, %rs_tid\n\
         \x20 %rs_v0 = zext i32 %rs_gtid32 to i64\n\
         \x20 %rs_r64 = zext i32 %rank to i64\n\
         \x20 %rs_soff = mul i64 %rs_r64, %slice_vec16\n\
         \x20 %rs_myr = call ptr addrspace(1) @__amda_sel8(i32 %rank, ptr addrspace(1) %recv0, ptr addrspace(1) %recv1, ptr addrspace(1) %recv2, ptr addrspace(1) %recv3, ptr addrspace(1) %recv4, ptr addrspace(1) %recv5, ptr addrspace(1) %recv6, ptr addrspace(1) %recv7)\n\
         \x20 %rs_avg_bit = and i32 %op_flags, 1\n\
         \x20 %rs_is_avg = icmp ne i32 %rs_avg_bit, 0\n\
         \x20 %rs_pull_bit = and i32 %op_flags, 4\n\
         \x20 %rs_want_push = icmp eq i32 %rs_pull_bit, 0\n\
         \x20 %rs_nr_f = uitofp i32 %nranks to float\n\
         \x20 %rs_inv_n = fdiv float 1.000000e+00, %rs_nr_f\n\
         \x20 %rs_is8 = icmp eq i32 %nranks, 8\n\
         \x20 %rs_big_sl = icmp ugt i64 %slice_vec16, 131072\n\
         \x20 %rs_push_ok = and i1 %rs_is8, %rs_has_stage\n\
         \x20 %rs_push_ok2 = and i1 %rs_push_ok, %rs_want_push\n\
         \x20 %rs_use_push8 = and i1 %rs_push_ok2, %rs_big_sl\n\
         \x20 br i1 %rs_use_push8, label %rs_p8_setup, label %rs_fallback_chk\n\
         rs_p8_setup:"
    );
    emit_load_stage_ptrs(out, "rs", "rs_stg");
    let _ = writeln!(
        out,
        "  %rs_p8_mysend = call ptr addrspace(1) @__amda_sel8(i32 %rank, ptr addrspace(1) %send0, ptr addrspace(1) %send1, ptr addrspace(1) %send2, ptr addrspace(1) %send3, ptr addrspace(1) %send4, ptr addrspace(1) %send5, ptr addrspace(1) %send6, ptr addrspace(1) %send7)"
    );
    emit_rotated_ptr8(out, "rsp8", "rsp8_st", "rs_stg", None);
    let _ = writeln!(
        out,
        "  %rs_subv_lt = icmp ult i64 %rs_scv, 262144\n\
         \x20 %rs_subv = select i1 %rs_subv_lt, i64 %rs_scv, i64 262144\n\
         \x20 %rs_p8_slot_stride = shl i64 %rs_subv, 3\n\
         \x20 %rs_p8_rk_off = mul i64 %rs_r64, %rs_subv\n\
         \x20 %rs_p8_mep_off = add i32 %rs_wg, {CTRL_RS_MID_EP_BASE}\n\
         \x20 %rs_p8_mep_off64 = zext i32 %rs_p8_mep_off to i64\n\
         \x20 %rs_p8_mep_ptr = getelementptr inbounds i32, ptr addrspace(1) %rs_my_ctrl, i64 %rs_p8_mep_off64\n\
         \x20 %rs_p8_mep0 = load volatile i32, ptr addrspace(1) %rs_p8_mep_ptr, align 4\n\
         \x20 %rs_p8_len0_lt = icmp ult i64 %slice_vec16, %rs_subv\n\
         \x20 %rs_p8_len0 = select i1 %rs_p8_len0_lt, i64 %slice_vec16, i64 %rs_subv"
    );
    for k in 1..8 {
        let _ = writeln!(
            out,
            "  %rs_p8_pk64_{k} = zext i32 %rsp8_rot_idx_rsp8_st_{k} to i64\n\
             \x20 %rs_p8_ps_{k} = mul i64 %rs_p8_pk64_{k}, %slice_vec16\n\
             \x20 %rs_p8_lpoff_{k} = mul i64 %rs_p8_pk64_{k}, %rs_subv\n\
             \x20 %rs0_psrc_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %rs_p8_mysend, i64 %rs_p8_ps_{k}\n\
             \x20 %rs0_pdst_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %rsp8_st_{k}, i64 %rs_p8_rk_off"
        );
    }
    // Prologue: push chunk 0 into slot 0.
    let _ = writeln!(
        out,
        "  %rs0_has2 = icmp ugt i64 %rs_p8_len0, %rs_stride64\n\
         \x20 %rs0_d2 = sub i64 %rs_p8_len0, %rs_stride64\n\
         \x20 %rs0_lim2 = select i1 %rs0_has2, i64 %rs0_d2, i64 0\n\
         \x20 br label %rs0_loop2\n\
         rs0_loop2:\n\
         \x20 %rs0_i = phi i64 [ %rs_v0, %rs_p8_setup ], [ %rs0_i_next, %rs0_body2 ]\n\
         \x20 %rs0_ok2 = icmp ult i64 %rs0_i, %rs0_lim2\n\
         \x20 br i1 %rs0_ok2, label %rs0_body2, label %rs0_tail\n\
         rs0_body2:\n\
         \x20 %rs0_i1 = add i64 %rs0_i, %rs_stride64"
    );
    emit_rs_p8_push_pair(out, "rs0", "%rs0_i", "%rs0_i1");
    let _ = writeln!(
        out,
        "  %rs0_i_next = add i64 %rs0_i, %rs_s2\n\
         \x20 br label %rs0_loop2\n\
         rs0_tail:\n\
         \x20 %rs0_tok = icmp ult i64 %rs0_i, %rs_p8_len0\n\
         \x20 br i1 %rs0_tok, label %rs0_tbody, label %rs_p8_cloop\n\
         rs0_tbody:"
    );
    for k in 1..8 {
        let _ = writeln!(
            out,
            "  %rs0_tsa_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %rs0_psrc_{k}, i64 %rs0_i\n\
             \x20 %rs0_tva_{k} = load <4 x i32>, ptr addrspace(1) %rs0_tsa_{k}, align 16"
        );
    }
    for k in 1..8 {
        let _ = writeln!(
            out,
            "  %rs0_tda_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %rs0_pdst_{k}, i64 %rs0_i\n\
             \x20 store <4 x i32> %rs0_tva_{k}, ptr addrspace(1) %rs0_tda_{k}, align 16, !nontemporal !0"
        );
    }
    let _ = writeln!(
        out,
        "  br label %rs_p8_cloop\n\
         rs_p8_cloop:\n\
         \x20 %rs_p8_prev_off = phi i64 [ 0, %rs0_tail ], [ 0, %rs0_tbody ], [ %rs_p8_next_off, %rs_p8_iter_done ]\n\
         \x20 %rs_p8_prev_slot = phi i32 [ 0, %rs0_tail ], [ 0, %rs0_tbody ], [ %rs_p8_next_slot, %rs_p8_iter_done ]\n\
         \x20 %rs_p8_next_off = phi i64 [ %rs_p8_len0, %rs0_tail ], [ %rs_p8_len0, %rs0_tbody ], [ %rs_p8_next_off2, %rs_p8_iter_done ]\n\
         \x20 %rs_p8_cep = phi i32 [ %rs_p8_mep0, %rs0_tail ], [ %rs_p8_mep0, %rs0_tbody ], [ %rs_p8_cep_next, %rs_p8_iter_done ]\n\
         \x20 %rs_p8_cidx = phi i32 [ 1, %rs0_tail ], [ 1, %rs0_tbody ], [ %rs_p8_cidx_next, %rs_p8_iter_done ]\n\
         \x20 %rs_p8_cep_next = add i32 %rs_p8_cep, 1"
    );
    emit_xgmi_wg_barrier_uncached(
        out,
        "rs",
        "p8mid",
        CTRL_RS_MID_BASE,
        "%rs_p8_cep_next",
        true,
    );
    let _ = writeln!(
        out,
        "  %rs_p8_prev_s64 = zext i32 %rs_p8_prev_slot to i64\n\
         \x20 %rs_p8_prev_soff = mul i64 %rs_p8_prev_s64, %rs_p8_slot_stride\n\
         \x20 %rs_p8_my_poff = add i64 %rs_soff, %rs_p8_prev_off\n\
         \x20 %rs_p8_prev_rsrc0 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %rs_p8_mysend, i64 %rs_p8_my_poff\n\
         \x20 %rs_p8_prev_rdst = getelementptr inbounds <4 x i32>, ptr addrspace(1) %rs_myr, i64 %rs_p8_prev_off"
    );
    for k in 1..8 {
        let _ = writeln!(
            out,
            "  %rs_p8_prev_lsoff_{k} = add i64 %rs_p8_prev_soff, %rs_p8_lpoff_{k}\n\
             \x20 %rs_p8_prev_rsrc{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %rsp8_st_0, i64 %rs_p8_prev_lsoff_{k}"
        );
    }
    let _ = writeln!(
        out,
        "  %rs_p8_has_next = icmp ult i64 %rs_p8_next_off, %slice_vec16\n\
         \x20 br i1 %rs_p8_has_next, label %rs_p8_pipe_prep, label %rs_p8_last_entry\n\
         rs_p8_pipe_prep:\n\
         \x20 %rs_p8_next_slot = and i32 %rs_p8_cidx, 1\n\
         \x20 %rs_p8_next_s64 = zext i32 %rs_p8_next_slot to i64\n\
         \x20 %rs_p8_next_soff = mul i64 %rs_p8_next_s64, %rs_p8_slot_stride\n\
         \x20 %rs_p8_dst_off = add i64 %rs_p8_next_soff, %rs_p8_rk_off\n\
         \x20 %rs_p8_rem = sub i64 %slice_vec16, %rs_p8_next_off\n\
         \x20 %rs_p8_nlt = icmp ult i64 %rs_p8_rem, %rs_subv\n\
         \x20 %rs_p8_nlen = select i1 %rs_p8_nlt, i64 %rs_p8_rem, i64 %rs_subv\n\
         \x20 %rs_p8_next_off2 = add i64 %rs_p8_next_off, %rs_p8_nlen\n\
         \x20 %rs_p8_cidx_next = add i32 %rs_p8_cidx, 1"
    );
    for k in 1..8 {
        let _ = writeln!(
            out,
            "  %rs_p8_ns_off_{k} = add i64 %rs_p8_ps_{k}, %rs_p8_next_off\n\
             \x20 %rsp_psrc_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %rs_p8_mysend, i64 %rs_p8_ns_off_{k}\n\
             \x20 %rsp_pdst_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %rsp8_st_{k}, i64 %rs_p8_dst_off"
        );
    }
    for k in 0..8 {
        let _ = writeln!(
            out,
            "  %rsp_rsrc{k} = bitcast ptr addrspace(1) %rs_p8_prev_rsrc{k} to ptr addrspace(1)"
        );
    }
    let _ = writeln!(
        out,
        "  %rsp_rdst = bitcast ptr addrspace(1) %rs_p8_prev_rdst to ptr addrspace(1)\n\
         \x20 %rs_p8_full_next = icmp eq i64 %rs_p8_nlen, %rs_subv\n\
         \x20 br i1 %rs_p8_full_next, label %rs_p8_fused_entry, label %rs_p8_rag_push_entry\n\
         rs_p8_fused_entry:\n\
         \x20 %rsf_has2 = icmp ugt i64 %rs_subv, %rs_stride64\n\
         \x20 %rsf_d2 = sub i64 %rs_subv, %rs_stride64\n\
         \x20 %rsf_lim2 = select i1 %rsf_has2, i64 %rsf_d2, i64 0\n\
         \x20 br label %rsf_loop2\n\
         rsf_loop2:\n\
         \x20 %rsf_i = phi i64 [ %rs_v0, %rs_p8_fused_entry ], [ %rsf_i_next, %rsf_body2 ]\n\
         \x20 %rsf_ok2 = icmp ult i64 %rsf_i, %rsf_lim2\n\
         \x20 br i1 %rsf_ok2, label %rsf_body2, label %rsf_tail\n\
         rsf_body2:\n\
         \x20 %rsf_i1 = add i64 %rsf_i, %rs_stride64"
    );
    // Alias `%rsf_psrc_*`, `%rsf_pdst_*`, `%rsf_rsrc*`, `%rsf_rdst` cleanly from `%rsp_*`!
    for k in 1..8 {
        let _ = writeln!(
            out,
            "  %rsf_psrc_{k} = bitcast ptr addrspace(1) %rsp_psrc_{k} to ptr addrspace(1)\n\
             \x20 %rsf_pdst_{k} = bitcast ptr addrspace(1) %rsp_pdst_{k} to ptr addrspace(1)"
        );
    }
    for k in 0..8 {
        let _ = writeln!(
            out,
            "  %rsf_rsrc{k} = bitcast ptr addrspace(1) %rsp_rsrc{k} to ptr addrspace(1)"
        );
    }
    let _ = writeln!(out, "  %rsf_rdst = bitcast ptr addrspace(1) %rsp_rdst to ptr addrspace(1)");
    emit_rs_p8_push_pair(out, "rsf", "%rsf_i", "%rsf_i1");
    emit_rs_p8_reduce_pair(out, "rsf", dt, "%rsf_i", "%rsf_i1");
    let _ = writeln!(
        out,
        "  %rsf_i_next = add i64 %rsf_i, %rs_s2\n\
         \x20 br label %rsf_loop2\n\
         rsf_tail:\n\
         \x20 %rsf_tok = icmp ult i64 %rsf_i, %rs_subv\n\
         \x20 br i1 %rsf_tok, label %rsf_tbody, label %rs_p8_iter_done\n\
         rsf_tbody:"
    );
    for k in 1..8 {
        let _ = writeln!(
            out,
            "  %rsf_tsa_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %rsp_psrc_{k}, i64 %rsf_i\n\
             \x20 %rsf_tva_{k} = load <4 x i32>, ptr addrspace(1) %rsf_tsa_{k}, align 16"
        );
    }
    for k in 1..8 {
        let _ = writeln!(
            out,
            "  %rsf_tda_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %rsp_pdst_{k}, i64 %rsf_i\n\
             \x20 store <4 x i32> %rsf_tva_{k}, ptr addrspace(1) %rsf_tda_{k}, align 16, !nontemporal !0"
        );
    }
    let _ = writeln!(
        out,
        "  %rsf_tlp_0 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %rsp_rsrc0, i64 %rsf_i\n\
         \x20 %rsf_tlv_0 = load <4 x i32>, ptr addrspace(1) %rsf_tlp_0, align 16"
    );
    for k in 1..8 {
        let _ = writeln!(
            out,
            "  %rsf_tlp_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %rsp_rsrc{k}, i64 %rsf_i\n\
             \x20 %rsf_tlv_{k} = load <4 x i32>, ptr addrspace(1) %rsf_tlp_{k}, align 16, !nontemporal !0"
        );
    }
    let ftsum = emit_tree_sum8_vec16(
        out,
        "rsf_t",
        dt,
        [
            "%rsf_tlv_0",
            "%rsf_tlv_1",
            "%rsf_tlv_2",
            "%rsf_tlv_3",
            "%rsf_tlv_4",
            "%rsf_tlv_5",
            "%rsf_tlv_6",
            "%rsf_tlv_7",
        ],
    );
    let ftpacked = emit_vec16_scale_and_pack(out, "rsf_tp", dt, &ftsum, "%rs_is_avg", "%rs_inv_n");
    let _ = writeln!(
        out,
        "  %rsf_trp = getelementptr inbounds <4 x i32>, ptr addrspace(1) %rsp_rdst, i64 %rsf_i\n\
         \x20 store <4 x i32> {ftpacked}, ptr addrspace(1) %rsf_trp, align 16\n\
         \x20 br label %rs_p8_iter_done\n\
         rs_p8_rag_push_entry:\n\
         \x20 %rsr_has2 = icmp ugt i64 %rs_p8_nlen, %rs_stride64\n\
         \x20 %rsr_d2 = sub i64 %rs_p8_nlen, %rs_stride64\n\
         \x20 %rsr_lim2 = select i1 %rsr_has2, i64 %rsr_d2, i64 0\n\
         \x20 br label %rsr_loop2\n\
         rsr_loop2:\n\
         \x20 %rsr_i = phi i64 [ %rs_v0, %rs_p8_rag_push_entry ], [ %rsr_i_next, %rsr_body2 ]\n\
         \x20 %rsr_ok2 = icmp ult i64 %rsr_i, %rsr_lim2\n\
         \x20 br i1 %rsr_ok2, label %rsr_body2, label %rsr_tail\n\
         rsr_body2:\n\
         \x20 %rsr_i1 = add i64 %rsr_i, %rs_stride64"
    );
    for k in 1..8 {
        let _ = writeln!(
            out,
            "  %rsr_psrc_{k} = bitcast ptr addrspace(1) %rsp_psrc_{k} to ptr addrspace(1)\n\
             \x20 %rsr_pdst_{k} = bitcast ptr addrspace(1) %rsp_pdst_{k} to ptr addrspace(1)"
        );
    }
    emit_rs_p8_push_pair(out, "rsr", "%rsr_i", "%rsr_i1");
    let _ = writeln!(
        out,
        "  %rsr_i_next = add i64 %rsr_i, %rs_s2\n\
         \x20 br label %rsr_loop2\n\
         rsr_tail:\n\
         \x20 %rsr_tok = icmp ult i64 %rsr_i, %rs_p8_nlen\n\
         \x20 br i1 %rsr_tok, label %rsr_tbody, label %rsr_red_entry\n\
         rsr_tbody:"
    );
    for k in 1..8 {
        let _ = writeln!(
            out,
            "  %rsr_tsa_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %rsp_psrc_{k}, i64 %rsr_i\n\
             \x20 %rsr_tva_{k} = load <4 x i32>, ptr addrspace(1) %rsr_tsa_{k}, align 16"
        );
    }
    for k in 1..8 {
        let _ = writeln!(
            out,
            "  %rsr_tda_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %rsp_pdst_{k}, i64 %rsr_i\n\
             \x20 store <4 x i32> %rsr_tva_{k}, ptr addrspace(1) %rsr_tda_{k}, align 16, !nontemporal !0"
        );
    }
    let _ = writeln!(out, "  br label %rsr_red_entry\nrsr_red_entry:");
    for k in 0..8 {
        let _ = writeln!(
            out,
            "  %rsr_red_rsrc{k} = bitcast ptr addrspace(1) %rsp_rsrc{k} to ptr addrspace(1)"
        );
    }
    let _ = writeln!(out, "  %rsr_red_rdst = bitcast ptr addrspace(1) %rsp_rdst to ptr addrspace(1)");
    emit_rs_p8_reduce_chunk(out, "rsr_red", dt, "%rs_subv", "rs_p8_iter_done");
    let _ = writeln!(
        out,
        "rs_p8_iter_done:\n\
         \x20 br label %rs_p8_cloop\n\
         rs_p8_last_entry:\n\
         \x20 %rs_p8_lrem = sub i64 %slice_vec16, %rs_p8_prev_off\n\
         \x20 %rs_p8_llt = icmp ult i64 %rs_p8_lrem, %rs_subv\n\
         \x20 %rs_p8_llen = select i1 %rs_p8_llt, i64 %rs_p8_lrem, i64 %rs_subv"
    );
    let _ = writeln!(out, "  br label %rsl_entry\nrsl_entry:");
    for k in 0..8 {
        let _ = writeln!(
            out,
            "  %rsl_rsrc{k} = bitcast ptr addrspace(1) %rs_p8_prev_rsrc{k} to ptr addrspace(1)"
        );
    }
    let _ = writeln!(out, "  %rsl_rdst = bitcast ptr addrspace(1) %rs_p8_prev_rdst to ptr addrspace(1)");
    emit_rs_p8_reduce_chunk(out, "rsl", dt, "%rs_p8_llen", "rs_p8_done");
    let _ = writeln!(
        out,
        "rs_p8_done:\n\
         \x20 %rs_p8_ist0 = icmp eq i32 %rs_tid, 0\n\
         \x20 br i1 %rs_p8_ist0, label %rs_p8_save_ep, label %rs_exit\n\
         rs_p8_save_ep:\n\
         \x20 store volatile i32 %rs_p8_cep_next, ptr addrspace(1) %rs_p8_mep_ptr, align 4\n\
         \x20 br label %rs_exit\n\
         rs_fallback_chk:\n\
         \x20 br i1 %rs_is8, label %rs_rot8, label %rs_vloop\n\
         rs_rot8:\n\
         \x20 %rs_soff_bytes = shl i64 %rs_soff, 4"
    );
    emit_rotated_ptr8(out, "rs", "rs_s8", "send", Some("%rs_soff_bytes"));
    let _ = writeln!(
        out,
        "  %rs8_has2 = icmp ugt i64 %slice_vec16, %rs_stride64\n\
         \x20 %rs8_d2 = sub i64 %slice_vec16, %rs_stride64\n\
         \x20 %rs8_lim2 = select i1 %rs8_has2, i64 %rs8_d2, i64 0\n\
         \x20 br label %rs_8loop2\n\
         rs_8loop2:\n\
         \x20 %rs8_v = phi i64 [ %rs_v0, %rs_rot8 ], [ %rs8_v_next, %rs_8body2 ]\n\
         \x20 %rs8_ok2 = icmp ult i64 %rs8_v, %rs8_lim2\n\
         \x20 br i1 %rs8_ok2, label %rs_8body2, label %rs_8tail\n\
         rs_8body2:\n\
         \x20 %rs8_v1 = add i64 %rs8_v, %rs_stride64"
    );
    for (sfx, ivar) in [("a", "%rs8_v"), ("b", "%rs8_v1")] {
        let _ = writeln!(
            out,
            "  %rs8_sp_{sfx}_0 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %rs_s8_0, i64 {ivar}\n\
             \x20 %rs8_sv_{sfx}_0 = load <4 x i32>, ptr addrspace(1) %rs8_sp_{sfx}_0, align 16"
        );
        for k in 1..8 {
            let _ = writeln!(
                out,
                "  %rs8_sp_{sfx}_{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %rs_s8_{k}, i64 {ivar}\n\
                 \x20 %rs8_sv_{sfx}_{k} = load <4 x i32>, ptr addrspace(1) %rs8_sp_{sfx}_{k}, align 16, !nontemporal !0"
            );
        }
    }
    for (sfx, ivar) in [("a", "%rs8_v"), ("b", "%rs8_v1")] {
        let rs_sum8 = emit_tree_sum8_vec16(
            out,
            &format!("rs8_{sfx}"),
            dt,
            [
                &format!("%rs8_sv_{sfx}_0"),
                &format!("%rs8_sv_{sfx}_1"),
                &format!("%rs8_sv_{sfx}_2"),
                &format!("%rs8_sv_{sfx}_3"),
                &format!("%rs8_sv_{sfx}_4"),
                &format!("%rs8_sv_{sfx}_5"),
                &format!("%rs8_sv_{sfx}_6"),
                &format!("%rs8_sv_{sfx}_7"),
            ],
        );
        let rs_packed8 = emit_vec16_scale_and_pack(
            out,
            &format!("rs8_p_{sfx}"),
            dt,
            &rs_sum8,
            "%rs_is_avg",
            "%rs_inv_n",
        );
        let _ = writeln!(
            out,
            "  %rs8_rp_{sfx} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %rs_myr, i64 {ivar}\n\
             \x20 store <4 x i32> {rs_packed8}, ptr addrspace(1) %rs8_rp_{sfx}, align 16"
        );
    }
    let _ = writeln!(
        out,
        "  %rs8_v_next = add i64 %rs8_v, %rs_s2\n\
         \x20 br label %rs_8loop2\n\
         rs_8tail:\n\
         \x20 %rs8_tok = icmp ult i64 %rs8_v, %slice_vec16\n\
         \x20 br i1 %rs8_tok, label %rs_8tbody, label %rs_exit\n\
         rs_8tbody:"
    );
    let _ = writeln!(
        out,
        "  %rs8_tsp0 = getelementptr inbounds <4 x i32>, ptr addrspace(1) %rs_s8_0, i64 %rs8_v\n\
         \x20 %rs8_tsv0 = load <4 x i32>, ptr addrspace(1) %rs8_tsp0, align 16"
    );
    for k in 1..8 {
        let _ = writeln!(
            out,
            "  %rs8_tsp{k} = getelementptr inbounds <4 x i32>, ptr addrspace(1) %rs_s8_{k}, i64 %rs8_v\n\
             \x20 %rs8_tsv{k} = load <4 x i32>, ptr addrspace(1) %rs8_tsp{k}, align 16, !nontemporal !0"
        );
    }
    let trs_sum8 = emit_tree_sum8_vec16(
        out,
        "rs8_t",
        dt,
        [
            "%rs8_tsv0",
            "%rs8_tsv1",
            "%rs8_tsv2",
            "%rs8_tsv3",
            "%rs8_tsv4",
            "%rs8_tsv5",
            "%rs8_tsv6",
            "%rs8_tsv7",
        ],
    );
    let trs_packed8 = emit_vec16_scale_and_pack(out, "rs8_tp", dt, &trs_sum8, "%rs_is_avg", "%rs_inv_n");
    let _ = writeln!(
        out,
        "  %rs8_trp = getelementptr inbounds <4 x i32>, ptr addrspace(1) %rs_myr, i64 %rs8_v\n\
         \x20 store <4 x i32> {trs_packed8}, ptr addrspace(1) %rs8_trp, align 16\n\
         \x20 br label %rs_exit"
    );
    let _ = writeln!(
        out,
        "rs_vloop:\n\
         \x20 %rs_v = phi i64 [ %rs_v0, %rs_fallback_chk ], [ %rs_v_next, %rs_store ]\n\
         \x20 %rs_vok = icmp ult i64 %rs_v, %slice_vec16\n\
         \x20 br i1 %rs_vok, label %rs_peers, label %rs_exit\n\
         rs_peers:\n\
         \x20 %rs_k = phi i32 [ 0, %rs_vloop ], [ %rs_k_next, %rs_peer_body ]\n\
         \x20 %rs_acc = phi {acc_ty} [ zeroinitializer, %rs_vloop ], [ %rs_acc_next, %rs_peer_body ]\n\
         \x20 %rs_rmore = icmp ult i32 %rs_k, %nranks\n\
         \x20 br i1 %rs_rmore, label %rs_peer_body, label %rs_store\n\
         rs_peer_body:\n\
         \x20 %rs_sum = add i32 %rank, %rs_k\n\
         \x20 %rs_ge = icmp uge i32 %rs_sum, %nranks\n\
         \x20 %rs_wrap = sub i32 %rs_sum, %nranks\n\
         \x20 %rs_peer = select i1 %rs_ge, i32 %rs_wrap, i32 %rs_sum\n\
         \x20 %rs_sbase = call ptr addrspace(1) @__amda_sel8(i32 %rs_peer, ptr addrspace(1) %send0, ptr addrspace(1) %send1, ptr addrspace(1) %send2, ptr addrspace(1) %send3, ptr addrspace(1) %send4, ptr addrspace(1) %send5, ptr addrspace(1) %send6, ptr addrspace(1) %send7)\n\
         \x20 %rs_idx = add i64 %rs_soff, %rs_v\n\
         \x20 %rs_sp = getelementptr inbounds <4 x i32>, ptr addrspace(1) %rs_sbase, i64 %rs_idx\n\
         \x20 %rs_sval = load <4 x i32>, ptr addrspace(1) %rs_sp, align 16, !nontemporal !0"
    );
    emit_vec16_unpack_add_into(out, "rs_u", dt, "%rs_acc", "%rs_sval", "%rs_acc_next");
    let _ = writeln!(
        out,
        "  %rs_k_next = add i32 %rs_k, 1\n\
         \x20 br label %rs_peers\n\
         rs_store:"
    );
    let packed = emit_vec16_scale_and_pack(out, "rs_p", dt, "%rs_acc", "%rs_is_avg", "%rs_inv_n");
    let _ = writeln!(
        out,
        "  %rs_rp = getelementptr inbounds <4 x i32>, ptr addrspace(1) %rs_myr, i64 %rs_v\n\
         \x20 store <4 x i32> {packed}, ptr addrspace(1) %rs_rp, align 16\n\
         \x20 %rs_v_next = add i64 %rs_v, %rs_stride64\n\
         \x20 br label %rs_vloop\n\
         rs_exit:"
    );
    emit_xgmi_wg_barrier(out, "rs", "b2", CTRL_RS_FLAG2_BASE, "%rs_epoch", true);
    out.push_str("  ret void\n}\n\n");
}

fn emit_scalar_load_f32(out: &mut String, reg: &str, ptr: &str, dt: ElemDtype) {
    emit_scalar_load_f32_ex(out, reg, ptr, dt, false);
}

fn emit_scalar_load_f32_ex(
    out: &mut String,
    reg: &str,
    ptr: &str,
    dt: ElemDtype,
    nontemporal: bool,
) {
    let nt = if nontemporal { ", !nontemporal !0" } else { "" };
    match dt {
        ElemDtype::F32 => {
            let _ = writeln!(out, "  {reg} = load float, ptr addrspace(1) {ptr}, align 4{nt}");
        }
        ElemDtype::F16 => {
            let _ = writeln!(
                out,
                "  {reg}_h = load half, ptr addrspace(1) {ptr}, align 2{nt}\n\
                 \x20 {reg} = fpext half {reg}_h to float"
            );
        }
        ElemDtype::Bf16 => {
            let _ = writeln!(
                out,
                "  {reg}_b = load i16, ptr addrspace(1) {ptr}, align 2{nt}\n\
                 \x20 {reg} = call float @__amda_bf16_to_f32(i16 {reg}_b)"
            );
        }
    }
}

fn emit_scalar_store_f32(out: &mut String, val: &str, ptr: &str, pfx: &str, dt: ElemDtype) {
    emit_scalar_store_f32_ex(out, val, ptr, pfx, dt, false);
}

fn emit_scalar_store_f32_ex(
    out: &mut String,
    val: &str,
    ptr: &str,
    pfx: &str,
    dt: ElemDtype,
    nontemporal: bool,
) {
    let nt = if nontemporal { ", !nontemporal !0" } else { "" };
    match dt {
        ElemDtype::F32 => {
            let _ = writeln!(out, "  store float {val}, ptr addrspace(1) {ptr}, align 4{nt}");
        }
        ElemDtype::F16 => {
            let _ = writeln!(
                out,
                "  %{pfx}_h = fptrunc float {val} to half\n\
                 \x20 store half %{pfx}_h, ptr addrspace(1) {ptr}, align 2{nt}"
            );
        }
        ElemDtype::Bf16 => {
            let _ = writeln!(
                out,
                "  %{pfx}_b = call i16 @__amda_f32_to_bf16(float {val})\n\
                 \x20 store i16 %{pfx}_b, ptr addrspace(1) {ptr}, align 2{nt}"
            );
        }
    }
}

fn emit_tp_residual_add_kernel(out: &mut String, dt: ElemDtype) {
    let kname = format!("amda_tp_residual_add_{}", dt.suffix());
    let ty = dt.mem_ty();
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) %hidden_out, ptr addrspace(1) readonly %ar_in, \
         ptr addrspace(1) readonly %residual_in, i64 %count) #0 {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %wg = call i32 @llvm.amdgcn.workgroup.id.x()"
    );
    emit_grid_stride32(out, "ra", "%stride32");
    let _ = writeln!(
        out,
        "  %stride64 = zext i32 %stride32 to i64\n\
         \x20 %base32 = shl i32 %wg, 8\n\
         \x20 %gtid = add i32 %base32, %tid\n\
         \x20 %i0 = zext i32 %gtid to i64\n\
         \x20 br label %loop\n\
         loop:\n\
         \x20 %i = phi i64 [ %i0, %entry ], [ %i_next, %body ]\n\
         \x20 %ok = icmp ult i64 %i, %count\n\
         \x20 br i1 %ok, label %body, label %exit\n\
         body:\n\
         \x20 %ap = getelementptr inbounds {ty}, ptr addrspace(1) %ar_in, i64 %i\n\
         \x20 %rp = getelementptr inbounds {ty}, ptr addrspace(1) %residual_in, i64 %i\n\
         \x20 %hp = getelementptr inbounds {ty}, ptr addrspace(1) %hidden_out, i64 %i"
    );
    emit_scalar_load_f32(out, "%ra_a", "%ap", dt);
    emit_scalar_load_f32(out, "%ra_r", "%rp", dt);
    let _ = writeln!(out, "  %ra_sum = fadd float %ra_a, %ra_r");
    emit_scalar_store_f32(out, "%ra_sum", "%hp", "ra_st", dt);
    let _ = writeln!(
        out,
        "  %i_next = add i64 %i, %stride64\n\
         \x20 br label %loop\n\
         exit:\n\
         \x20 ret void\n\
         }}\n"
    );
}

fn emit_lds_256_sum_reduce(out: &mut String, pfx: &str, tid_var: &str, val_f32: &str) -> String {
    let _ = writeln!(
        out,
        "  %{pfx}_tid64 = zext i32 {tid_var} to i64\n\
         \x20 %{pfx}_slot = getelementptr inbounds [256 x float], ptr addrspace(3) @amda_xgmi.lds_ss, i64 0, i64 %{pfx}_tid64\n\
         \x20 store float {val_f32}, ptr addrspace(3) %{pfx}_slot, align 4\n\
         \x20 call void @llvm.amdgcn.s.barrier()"
    );
    for (step, stride) in [128u32, 64, 32, 16, 8, 4, 2, 1].into_iter().enumerate() {
        let lbl = format!("{pfx}_r{stride}");
        let next_lbl = format!("{pfx}_n{stride}");
        let _ = writeln!(
            out,
            "  %{pfx}_c{step} = icmp ult i32 {tid_var}, {stride}\n\
             \x20 br i1 %{pfx}_c{step}, label %{lbl}, label %{next_lbl}\n\
             {lbl}:\n\
             \x20 %{pfx}_pidx{step} = add i32 {tid_var}, {stride}\n\
             \x20 %{pfx}_pidx64_{step} = zext i32 %{pfx}_pidx{step} to i64\n\
             \x20 %{pfx}_pp{step} = getelementptr inbounds [256 x float], ptr addrspace(3) @amda_xgmi.lds_ss, i64 0, i64 %{pfx}_pidx64_{step}\n\
             \x20 %{pfx}_va{step} = load float, ptr addrspace(3) %{pfx}_slot, align 4\n\
             \x20 %{pfx}_vb{step} = load float, ptr addrspace(3) %{pfx}_pp{step}, align 4\n\
             \x20 %{pfx}_vs{step} = fadd float %{pfx}_va{step}, %{pfx}_vb{step}\n\
             \x20 store float %{pfx}_vs{step}, ptr addrspace(3) %{pfx}_slot, align 4\n\
             \x20 br label %{next_lbl}\n\
             {next_lbl}:\n\
             \x20 call void @llvm.amdgcn.s.barrier()"
        );
    }
    let res = format!("%{pfx}_total_lds");
    let _ = writeln!(
        out,
        "  {res} = load float, ptr addrspace(3) @amda_xgmi.lds_ss, align 4"
    );
    res
}

fn emit_tp_rmsnorm_kernel(out: &mut String, dt: ElemDtype) {
    let kname = format!("amda_tp_rmsnorm_{}", dt.suffix());
    let ty = dt.mem_ty();
    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) %norm_out, ptr addrspace(1) readonly %hidden_in, \
         ptr addrspace(1) readonly %weight, i64 %count, float %eps) #0 {{\n\
         entry:\n\
         \x20 %tid = call i32 @llvm.amdgcn.workitem.id.x()\n\
         \x20 %i0 = zext i32 %tid to i64\n\
         \x20 br label %ss_loop\n\
         ss_loop:\n\
         \x20 %i = phi i64 [ %i0, %entry ], [ %i_next, %ss_body ]\n\
         \x20 %ss = phi float [ 0.000000e+00, %entry ], [ %ss_next, %ss_body ]\n\
         \x20 %ok = icmp ult i64 %i, %count\n\
         \x20 br i1 %ok, label %ss_body, label %ss_reduce\n\
         ss_body:\n\
         \x20 %hp = getelementptr inbounds {ty}, ptr addrspace(1) %hidden_in, i64 %i"
    );
    emit_scalar_load_f32(out, "%rn_v", "%hp", dt);
    let _ = writeln!(
        out,
        "  %ss_next = call float @llvm.fma.f32(float %rn_v, float %rn_v, float %ss)\n\
         \x20 %i_next = add i64 %i, 256\n\
         \x20 br label %ss_loop\n\
         ss_reduce:"
    );
    let total_ss = emit_lds_256_sum_reduce(out, "rn", "%tid", "%ss");
    let _ = writeln!(
        out,
        "  %rn_cnt_f = uitofp i64 %count to float\n\
         \x20 %rn_mean = fdiv float {total_ss}, %rn_cnt_f\n\
         \x20 %rn_veps = fadd float %rn_mean, %eps\n\
         \x20 %rn_rms = call float @llvm.sqrt.f32(float %rn_veps)\n\
         \x20 %rn_inv = fdiv float 1.000000e+00, %rn_rms\n\
         \x20 br label %norm_loop\n\
         norm_loop:\n\
         \x20 %ni = phi i64 [ %i0, %rn_n1 ], [ %ni_next, %norm_body ]\n\
         \x20 %nok = icmp ult i64 %ni, %count\n\
         \x20 br i1 %nok, label %norm_body, label %exit\n\
         norm_body:\n\
         \x20 %nhp = getelementptr inbounds {ty}, ptr addrspace(1) %hidden_in, i64 %ni\n\
         \x20 %nwp = getelementptr inbounds {ty}, ptr addrspace(1) %weight, i64 %ni\n\
         \x20 %nop = getelementptr inbounds {ty}, ptr addrspace(1) %norm_out, i64 %ni"
    );
    emit_scalar_load_f32(out, "%rn_h", "%nhp", dt);
    emit_scalar_load_f32(out, "%rn_w", "%nwp", dt);
    let _ = writeln!(
        out,
        "  %rn_scaled = fmul float %rn_h, %rn_inv\n\
         \x20 %rn_res = fmul float %rn_scaled, %rn_w"
    );
    emit_scalar_store_f32(out, "%rn_res", "%nop", "rn_st", dt);
    let _ = writeln!(
        out,
        "  %ni_next = add i64 %ni, 256\n\
         \x20 br label %norm_loop\n\
         exit:\n\
         \x20 ret void\n\
         }}\n"
    );
}

/// Emits shared Stage 2 + Stage 3 (Peer AllReduce + ResidualAdd + hidden_out + Cross-WG RMSNorm)
/// used by both `amda_nccl_xgmi_oneshot_res_rmsnorm_*` and `amda_nccl_xgmi_gemv_ar_res_rmsnorm_*`.
fn emit_tp_stage2_and_3(
    out: &mut String,
    pfx: &str,
    dt: ElemDtype,
    elem_count_i64: &str,
    wg_r0_i64: &str,
    wg_r1_i64: &str,
    wave_size: u32,
) {
    let ty = dt.mem_ty();
    let eb = u64::from(dt.elem_bytes());
    let _ = writeln!(
        out,
        "  %{pfx}_tid64 = zext i32 %{pfx}_tid to i64\n\
         \x20 %{pfx}_i0 = add i64 {wg_r0_i64}, %{pfx}_tid64\n\
         \x20 %{pfx}_avg_bit = and i32 %op_flags, 1\n\
         \x20 %{pfx}_is_avg = icmp ne i32 %{pfx}_avg_bit, 0\n\
         \x20 %{pfx}_nr_f = uitofp i32 %nranks to float\n\
         \x20 %{pfx}_inv_n = fdiv float 1.000000e+00, %{pfx}_nr_f\n\
         \x20 %{pfx}_has_ar_out = icmp ne ptr addrspace(1) %ar_out_ptr, null\n\
         \x20 %{pfx}_is8 = icmp eq i32 %nranks, 8\n\
         \x20 br i1 %{pfx}_is8, label %{pfx}_s2_8setup, label %{pfx}_s2_loop\n\
         {pfx}_s2_8setup:"
    );
    let slot_off_var = format!("%{pfx}_slot_off");
    let sym8_pfx = format!("{pfx}_s8");
    emit_rotated_ptr8(out, pfx, &sym8_pfx, "sym", Some(&slot_off_var));
    let _ = writeln!(
        out,
        "  br label %{pfx}_s2_8loop\n\
         {pfx}_s2_8loop:\n\
         \x20 %{pfx}_8i = phi i64 [ %{pfx}_i0, %{pfx}_s2_8setup ], [ %{pfx}_8i_next, %{pfx}_s2_8st ]\n\
         \x20 %{pfx}_8ss_acc = phi float [ 0.000000e+00, %{pfx}_s2_8setup ], [ %{pfx}_8ss_next, %{pfx}_s2_8st ]\n\
         \x20 %{pfx}_8ok = icmp ult i64 %{pfx}_8i, {wg_r1_i64}\n\
         \x20 br i1 %{pfx}_8ok, label %{pfx}_s2_8body, label %{pfx}_s2_done\n\
         {pfx}_s2_8body:"
    );
    for k in 0..8 {
        let _ = writeln!(
            out,
            "  %{pfx}_8pp{k} = getelementptr inbounds {ty}, ptr addrspace(1) %{sym8_pfx}_{k}, i64 %{pfx}_8i"
        );
        emit_scalar_load_f32_ex(
            out,
            &format!("%{pfx}_8pv{k}"),
            &format!("%{pfx}_8pp{k}"),
            dt,
            true,
        );
    }
    let _ = writeln!(
        out,
        "  %{pfx}_8s01 = fadd float %{pfx}_8pv0, %{pfx}_8pv1\n\
         \x20 %{pfx}_8s23 = fadd float %{pfx}_8pv2, %{pfx}_8pv3\n\
         \x20 %{pfx}_8s45 = fadd float %{pfx}_8pv4, %{pfx}_8pv5\n\
         \x20 %{pfx}_8s67 = fadd float %{pfx}_8pv6, %{pfx}_8pv7\n\
         \x20 %{pfx}_8s03 = fadd float %{pfx}_8s01, %{pfx}_8s23\n\
         \x20 %{pfx}_8s47 = fadd float %{pfx}_8s45, %{pfx}_8s67\n\
         \x20 %{pfx}_8sum = fadd float %{pfx}_8s03, %{pfx}_8s47\n\
         \x20 %{pfx}_8ar_avg = fmul float %{pfx}_8sum, %{pfx}_inv_n\n\
         \x20 %{pfx}_8ar_fin = select i1 %{pfx}_is_avg, float %{pfx}_8ar_avg, float %{pfx}_8sum\n\
         \x20 br i1 %{pfx}_has_ar_out, label %{pfx}_8write_ar, label %{pfx}_8add_res\n\
         {pfx}_8write_ar:\n\
         \x20 %{pfx}_8arp = getelementptr inbounds {ty}, ptr addrspace(1) %ar_out_ptr, i64 %{pfx}_8i"
    );
    emit_scalar_store_f32(
        out,
        &format!("%{pfx}_8ar_fin"),
        &format!("%{pfx}_8arp"),
        &format!("{pfx}_8war"),
        dt,
    );
    let _ = writeln!(
        out,
        "  br label %{pfx}_8add_res\n\
         {pfx}_8add_res:\n\
         \x20 %{pfx}_8resp = getelementptr inbounds {ty}, ptr addrspace(1) %residual_ptr, i64 %{pfx}_8i"
    );
    emit_scalar_load_f32(out, &format!("%{pfx}_8rv"), &format!("%{pfx}_8resp"), dt);
    let _ = writeln!(
        out,
        "  %{pfx}_8h = fadd float %{pfx}_8ar_fin, %{pfx}_8rv\n\
         \x20 %{pfx}_8hp = getelementptr inbounds {ty}, ptr addrspace(1) %hidden_out_ptr, i64 %{pfx}_8i"
    );
    emit_scalar_store_f32(
        out,
        &format!("%{pfx}_8h"),
        &format!("%{pfx}_8hp"),
        &format!("{pfx}_8wh"),
        dt,
    );
    let _ = writeln!(
        out,
        "  %{pfx}_8ss_next = call float @llvm.fma.f32(float %{pfx}_8h, float %{pfx}_8h, float %{pfx}_8ss_acc)\n\
         \x20 %{pfx}_8lidx = sub i64 %{pfx}_8i, {wg_r0_i64}\n\
         \x20 %{pfx}_8lds_ok = icmp ult i64 %{pfx}_8lidx, 256\n\
         \x20 br i1 %{pfx}_8lds_ok, label %{pfx}_8lds_st, label %{pfx}_s2_8st\n\
         {pfx}_8lds_st:\n\
         \x20 %{pfx}_8lds_p = getelementptr inbounds [256 x float], ptr addrspace(3) @amda_xgmi.lds_h, i64 0, i64 %{pfx}_8lidx\n\
         \x20 store float %{pfx}_8h, ptr addrspace(3) %{pfx}_8lds_p, align 4\n\
         \x20 br label %{pfx}_s2_8st\n\
         {pfx}_s2_8st:\n\
         \x20 %{pfx}_8i_next = add i64 %{pfx}_8i, 256\n\
         \x20 br label %{pfx}_s2_8loop\n\
         {pfx}_s2_loop:\n\
         \x20 %{pfx}_i = phi i64 [ %{pfx}_i0, %{pfx}_s2_entry ], [ %{pfx}_i_next, %{pfx}_s2_st ]\n\
         \x20 %{pfx}_ss_acc = phi float [ 0.000000e+00, %{pfx}_s2_entry ], [ %{pfx}_ss_next, %{pfx}_s2_st ]\n\
         \x20 %{pfx}_ok = icmp ult i64 %{pfx}_i, {wg_r1_i64}\n\
         \x20 br i1 %{pfx}_ok, label %{pfx}_s2_peers, label %{pfx}_s2_done\n\
         {pfx}_s2_peers:\n\
         \x20 %{pfx}_k = phi i32 [ 0, %{pfx}_s2_loop ], [ %{pfx}_k_next, %{pfx}_s2_pbody ]\n\
         \x20 %{pfx}_sum = phi float [ 0.000000e+00, %{pfx}_s2_loop ], [ %{pfx}_sum_next, %{pfx}_s2_pbody ]\n\
         \x20 %{pfx}_pmore = icmp ult i32 %{pfx}_k, %nranks\n\
         \x20 br i1 %{pfx}_pmore, label %{pfx}_s2_pbody, label %{pfx}_s2_res\n\
         {pfx}_s2_pbody:\n\
         \x20 %{pfx}_sr = add i32 %rank, %{pfx}_k\n\
         \x20 %{pfx}_ge = icmp uge i32 %{pfx}_sr, %nranks\n\
         \x20 %{pfx}_wr = sub i32 %{pfx}_sr, %nranks\n\
         \x20 %{pfx}_peer = select i1 %{pfx}_ge, i32 %{pfx}_wr, i32 %{pfx}_sr\n\
         \x20 %{pfx}_psb = call ptr addrspace(1) @__amda_sel8(i32 %{pfx}_peer, ptr addrspace(1) %sym0, ptr addrspace(1) %sym1, ptr addrspace(1) %sym2, ptr addrspace(1) %sym3, ptr addrspace(1) %sym4, ptr addrspace(1) %sym5, ptr addrspace(1) %sym6, ptr addrspace(1) %sym7)\n\
         \x20 %{pfx}_pss = getelementptr inbounds i8, ptr addrspace(1) %{pfx}_psb, i64 %{pfx}_slot_off\n\
         \x20 %{pfx}_pp = getelementptr inbounds {ty}, ptr addrspace(1) %{pfx}_pss, i64 %{pfx}_i"
    );
    emit_scalar_load_f32_ex(out, &format!("%{pfx}_pv"), &format!("%{pfx}_pp"), dt, true);
    let _ = writeln!(
        out,
        "  %{pfx}_sum_next = fadd float %{pfx}_sum, %{pfx}_pv\n\
         \x20 %{pfx}_k_next = add i32 %{pfx}_k, 1\n\
         \x20 br label %{pfx}_s2_peers\n\
         {pfx}_s2_res:\n\
         \x20 %{pfx}_ar_avg = fmul float %{pfx}_sum, %{pfx}_inv_n\n\
         \x20 %{pfx}_ar_fin = select i1 %{pfx}_is_avg, float %{pfx}_ar_avg, float %{pfx}_sum\n\
         \x20 br i1 %{pfx}_has_ar_out, label %{pfx}_write_ar, label %{pfx}_add_res\n\
         {pfx}_write_ar:\n\
         \x20 %{pfx}_arp = getelementptr inbounds {ty}, ptr addrspace(1) %ar_out_ptr, i64 %{pfx}_i"
    );
    emit_scalar_store_f32(
        out,
        &format!("%{pfx}_ar_fin"),
        &format!("%{pfx}_arp"),
        &format!("{pfx}_war"),
        dt,
    );
    let _ = writeln!(
        out,
        "  br label %{pfx}_add_res\n\
         {pfx}_add_res:\n\
         \x20 %{pfx}_resp = getelementptr inbounds {ty}, ptr addrspace(1) %residual_ptr, i64 %{pfx}_i"
    );
    emit_scalar_load_f32(out, &format!("%{pfx}_rv"), &format!("%{pfx}_resp"), dt);
    let _ = writeln!(
        out,
        "  %{pfx}_h = fadd float %{pfx}_ar_fin, %{pfx}_rv\n\
         \x20 %{pfx}_hp = getelementptr inbounds {ty}, ptr addrspace(1) %hidden_out_ptr, i64 %{pfx}_i"
    );
    emit_scalar_store_f32(
        out,
        &format!("%{pfx}_h"),
        &format!("%{pfx}_hp"),
        &format!("{pfx}_wh"),
        dt,
    );
    let _ = writeln!(
        out,
        "  %{pfx}_ss_next = call float @llvm.fma.f32(float %{pfx}_h, float %{pfx}_h, float %{pfx}_ss_acc)\n\
         \x20 %{pfx}_lidx = sub i64 %{pfx}_i, {wg_r0_i64}\n\
         \x20 %{pfx}_lds_ok = icmp ult i64 %{pfx}_lidx, 256\n\
         \x20 br i1 %{pfx}_lds_ok, label %{pfx}_lds_st, label %{pfx}_s2_st\n\
         {pfx}_lds_st:\n\
         \x20 %{pfx}_lds_p = getelementptr inbounds [256 x float], ptr addrspace(3) @amda_xgmi.lds_h, i64 0, i64 %{pfx}_lidx\n\
         \x20 store float %{pfx}_h, ptr addrspace(3) %{pfx}_lds_p, align 4\n\
         \x20 br label %{pfx}_s2_st\n\
         {pfx}_s2_st:\n\
         \x20 %{pfx}_i_next = add i64 %{pfx}_i, 256\n\
         \x20 br label %{pfx}_s2_loop\n\
         {pfx}_s2_done:\n\
         \x20 %{pfx}_final_ss_acc = phi float [ %{pfx}_ss_acc, %{pfx}_s2_loop ], [ %{pfx}_8ss_acc, %{pfx}_s2_8loop ]"
    );
    let wg_ss = emit_lds_256_sum_reduce(
        out,
        &format!("{pfx}_wgs"),
        &format!("%{pfx}_tid"),
        &format!("%{pfx}_final_ss_acc"),
    );
    let _ = eb;
    let _ = writeln!(
        out,
        "  %{pfx}_pass = lshr i32 %{pfx}_sub_ep, 2\n\
         \x20 %{pfx}_target_done = mul i32 %{pfx}_pass, 64\n\
         \x20 %{pfx}_target64 = add i32 %{pfx}_target_done, 64\n\
         \x20 %{pfx}_slot_x64 = shl i32 %{pfx}_slot, 6\n\
         \x20 %{pfx}_pbase32 = add i32 {CTRL_TP_PARTIAL_SS_BASE}, %{pfx}_slot_x64\n\
         \x20 %{pfx}_pbase64 = zext i32 %{pfx}_pbase32 to i64\n\
         \x20 %{pfx}_s3_t0 = icmp eq i32 %{pfx}_tid, 0\n\
         \x20 br i1 %{pfx}_s3_t0, label %{pfx}_pub_ss, label %{pfx}_s3_arr_sync\n\
         {pfx}_pub_ss:\n\
         \x20 %{pfx}_ps_idx = add i32 %{pfx}_pbase32, %{pfx}_wg\n\
         \x20 %{pfx}_ps_idx64 = zext i32 %{pfx}_ps_idx to i64\n\
         \x20 %{pfx}_ps_ptr = getelementptr inbounds i32, ptr addrspace(1) %{pfx}_my_ctrl, i64 %{pfx}_ps_idx64\n\
         \x20 store float {wg_ss}, ptr addrspace(1) %{pfx}_ps_ptr, align 4\n\
         \x20 fence syncscope(\"agent\") release\n\
         \x20 %{pfx}_arr_idx = add i32 {CTRL_TP_WG_ARRIVED_BASE}, %{pfx}_slot\n\
         \x20 %{pfx}_arr_idx64 = zext i32 %{pfx}_arr_idx to i64\n\
         \x20 %{pfx}_arr_ptr = getelementptr inbounds i32, ptr addrspace(1) %{pfx}_my_ctrl, i64 %{pfx}_arr_idx64\n\
         \x20 %{pfx}_ignored = atomicrmw add ptr addrspace(1) %{pfx}_arr_ptr, i32 1 syncscope(\"agent\") acq_rel, align 4\n\
         \x20 br label %{pfx}_wait_all_wg\n\
         {pfx}_wait_all_wg:\n\
         \x20 %{pfx}_got_arr = load atomic volatile i32, ptr addrspace(1) %{pfx}_arr_ptr syncscope(\"agent\") acquire, align 4\n\
         \x20 %{pfx}_adiff = sub i32 %{pfx}_got_arr, %{pfx}_target64\n\
         \x20 %{pfx}_aok = icmp ult i32 %{pfx}_adiff, 2147483648\n\
         \x20 br i1 %{pfx}_aok, label %{pfx}_s3_arr_sync, label %{pfx}_wait_all_wg"
    );
    if wave_size == 64 {
        let _ = writeln!(
            out,
            "{pfx}_s3_arr_sync:\n\
             \x20 call void @llvm.amdgcn.s.barrier()\n\
             \x20 %{pfx}_is_w0 = icmp ult i32 %{pfx}_tid, 64\n\
             \x20 br i1 %{pfx}_is_w0, label %{pfx}_w0_sum, label %{pfx}_s3_sync\n\
             {pfx}_w0_sum:\n\
             \x20 fence syncscope(\"agent\") acquire\n\
             \x20 %{pfx}_w0_pwi = add i64 %{pfx}_pbase64, %{pfx}_tid64\n\
             \x20 %{pfx}_w0_pwptr = getelementptr inbounds i32, ptr addrspace(1) %{pfx}_my_ctrl, i64 %{pfx}_w0_pwi\n\
             \x20 %{pfx}_w0_val = load volatile float, ptr addrspace(1) %{pfx}_w0_pwptr, align 4"
        );
        let tot = emit_wave_f32_sum_reduce(
            out,
            &format!("{pfx}_w0r"),
            &format!("%{pfx}_tid"),
            &format!("%{pfx}_w0_val"),
            64,
        );
        let _ = writeln!(
            out,
            "  %{pfx}_w0_t0 = icmp eq i32 %{pfx}_tid, 0\n\
             \x20 br i1 %{pfx}_w0_t0, label %{pfx}_w0_calc, label %{pfx}_s3_sync\n\
             {pfx}_w0_calc:\n\
             \x20 %{pfx}_cnt_f = uitofp i64 {elem_count_i64} to float\n\
             \x20 %{pfx}_mean = fdiv float {tot}, %{pfx}_cnt_f\n\
             \x20 %{pfx}_veps = fadd float %{pfx}_mean, %eps\n\
             \x20 %{pfx}_rms = call float @llvm.sqrt.f32(float %{pfx}_veps)\n\
             \x20 %{pfx}_inv_r = fdiv float 1.000000e+00, %{pfx}_rms\n\
             \x20 store float %{pfx}_inv_r, ptr addrspace(3) @amda_xgmi.lds_inv_rms, align 4\n\
             \x20 br label %{pfx}_s3_sync"
        );
    } else {
        let _ = writeln!(
            out,
            "{pfx}_s3_arr_sync:\n\
             \x20 call void @llvm.amdgcn.s.barrier()\n\
             \x20 %{pfx}_r0_t0 = icmp eq i32 %{pfx}_tid, 0\n\
             \x20 br i1 %{pfx}_r0_t0, label %{pfx}_s64_loop, label %{pfx}_s3_sync\n\
             {pfx}_s64_loop:\n\
             \x20 %{pfx}_wi = phi i32 [ 0, %{pfx}_s3_arr_sync ], [ %{pfx}_wi_next, %{pfx}_s64_body ]\n\
             \x20 %{pfx}_tot = phi float [ 0.000000e+00, %{pfx}_s3_arr_sync ], [ %{pfx}_tot_next, %{pfx}_s64_body ]\n\
             \x20 %{pfx}_wmore = icmp ult i32 %{pfx}_wi, 64\n\
             \x20 br i1 %{pfx}_wmore, label %{pfx}_s64_body, label %{pfx}_s64_done\n\
             {pfx}_s64_body:\n\
             \x20 %{pfx}_wi64 = zext i32 %{pfx}_wi to i64\n\
             \x20 %{pfx}_pwi = add i64 %{pfx}_pbase64, %{pfx}_wi64\n\
             \x20 %{pfx}_pwptr = getelementptr inbounds i32, ptr addrspace(1) %{pfx}_my_ctrl, i64 %{pfx}_pwi\n\
             \x20 %{pfx}_wval = load volatile float, ptr addrspace(1) %{pfx}_pwptr, align 4\n\
             \x20 %{pfx}_tot_next = fadd float %{pfx}_tot, %{pfx}_wval\n\
             \x20 %{pfx}_wi_next = add i32 %{pfx}_wi, 1\n\
             \x20 br label %{pfx}_s64_loop\n\
             {pfx}_s64_done:\n\
             \x20 %{pfx}_cnt_f = uitofp i64 {elem_count_i64} to float\n\
             \x20 %{pfx}_mean = fdiv float %{pfx}_tot, %{pfx}_cnt_f\n\
             \x20 %{pfx}_veps = fadd float %{pfx}_mean, %eps\n\
             \x20 %{pfx}_rms = call float @llvm.sqrt.f32(float %{pfx}_veps)\n\
             \x20 %{pfx}_inv_r = fdiv float 1.000000e+00, %{pfx}_rms\n\
             \x20 store float %{pfx}_inv_r, ptr addrspace(3) @amda_xgmi.lds_inv_rms, align 4\n\
             \x20 br label %{pfx}_s3_sync"
        );
    }
    let _ = writeln!(
        out,
        "{pfx}_s3_sync:\n\
         \x20 call void @llvm.amdgcn.s.barrier()\n\
         \x20 %{pfx}_inv_rms = load float, ptr addrspace(3) @amda_xgmi.lds_inv_rms, align 4\n\
         \x20 br label %{pfx}_s3_loop\n\
         {pfx}_s3_loop:\n\
         \x20 %{pfx}_ni = phi i64 [ %{pfx}_i0, %{pfx}_s3_sync ], [ %{pfx}_ni_next, %{pfx}_s3_st ]\n\
         \x20 %{pfx}_nok = icmp ult i64 %{pfx}_ni, {wg_r1_i64}\n\
         \x20 br i1 %{pfx}_nok, label %{pfx}_s3_body, label %{pfx}_finish\n\
         {pfx}_s3_body:\n\
         \x20 %{pfx}_nlidx = sub i64 %{pfx}_ni, {wg_r0_i64}\n\
         \x20 %{pfx}_nlds_ok = icmp ult i64 %{pfx}_nlidx, 256\n\
         \x20 br i1 %{pfx}_nlds_ok, label %{pfx}_s3_lds_ld, label %{pfx}_s3_hbm_ld\n\
         {pfx}_s3_lds_ld:\n\
         \x20 %{pfx}_nlds_p = getelementptr inbounds [256 x float], ptr addrspace(3) @amda_xgmi.lds_h, i64 0, i64 %{pfx}_nlidx\n\
         \x20 %{pfx}_nh_lds = load float, ptr addrspace(3) %{pfx}_nlds_p, align 4\n\
         \x20 br label %{pfx}_s3_calc\n\
         {pfx}_s3_hbm_ld:\n\
         \x20 %{pfx}_nhp = getelementptr inbounds {ty}, ptr addrspace(1) %hidden_out_ptr, i64 %{pfx}_ni"
    );
    emit_scalar_load_f32(out, &format!("%{pfx}_nh_hbm"), &format!("%{pfx}_nhp"), dt);
    let _ = writeln!(
        out,
        "  br label %{pfx}_s3_calc\n\
         {pfx}_s3_calc:\n\
         \x20 %{pfx}_nh = phi float [ %{pfx}_nh_lds, %{pfx}_s3_lds_ld ], [ %{pfx}_nh_hbm, %{pfx}_s3_hbm_ld ]\n\
         \x20 %{pfx}_nwp = getelementptr inbounds {ty}, ptr addrspace(1) %weight_ptr, i64 %{pfx}_ni\n\
         \x20 %{pfx}_nop = getelementptr inbounds {ty}, ptr addrspace(1) %norm_out_ptr, i64 %{pfx}_ni"
    );
    emit_scalar_load_f32(out, &format!("%{pfx}_nw"), &format!("%{pfx}_nwp"), dt);
    let _ = writeln!(
        out,
        "  %{pfx}_nsc = fmul float %{pfx}_nh, %{pfx}_inv_rms\n\
         \x20 %{pfx}_nout = fmul float %{pfx}_nsc, %{pfx}_nw"
    );
    emit_scalar_store_f32(
        out,
        &format!("%{pfx}_nout"),
        &format!("%{pfx}_nop"),
        &format!("{pfx}_wn"),
        dt,
    );
    let _ = writeln!(
        out,
        "  br label %{pfx}_s3_st\n\
         {pfx}_s3_st:\n\
         \x20 %{pfx}_ni_next = add i64 %{pfx}_ni, 256\n\
         \x20 br label %{pfx}_s3_loop\n\
         {pfx}_finish:"
    );
}

fn emit_oneshot_res_rmsnorm_kernel(out: &mut String, dt: ElemDtype, wave_size: u32) {
    let kname = format!("amda_nccl_xgmi_oneshot_res_rmsnorm_{}", dt.suffix());
    let sym_sig = emit_peer_args_sig("sym");
    let ctrl_sig = emit_ctrl_args_sig();
    let ty = dt.mem_ty();

    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) readonly %send_ptr, ptr addrspace(1) %ar_out_ptr, \
         ptr addrspace(1) readonly %residual_ptr, ptr addrspace(1) %hidden_out_ptr, \
         ptr addrspace(1) readonly %weight_ptr, ptr addrspace(1) %norm_out_ptr, \
         {sym_sig}, {ctrl_sig}, \
         i32 %rank, i32 %nranks, i64 %count, i32 %op_flags, i64 %slot_stride_bytes, float %eps) #0 {{\n\
         entry:"
    );
    emit_epoch_prologue(out, "tp", CTRL_TP_EPOCH_BASE);
    let _ = writeln!(
        out,
        "  %tp_sub_ep = sub i32 %tp_epoch, 1\n\
         \x20 %tp_slot = and i32 %tp_sub_ep, 3\n\
         \x20 %tp_slot64 = zext i32 %tp_slot to i64\n\
         \x20 %tp_slot_off = mul i64 %tp_slot64, %slot_stride_bytes\n\
         \x20 %tp_wg64 = zext i32 %tp_wg to i64\n\
         \x20 %tp_wg1 = add i64 %tp_wg64, 1\n\
         \x20 %tp_r0_num = mul i64 %tp_wg64, %count\n\
         \x20 %tp_r0 = udiv i64 %tp_r0_num, 64\n\
         \x20 %tp_r1_num = mul i64 %tp_wg1, %count\n\
         \x20 %tp_r1 = udiv i64 %tp_r1_num, 64\n\
         \x20 %tp_mysym_b = call ptr addrspace(1) @__amda_sel8(i32 %rank, ptr addrspace(1) %sym0, ptr addrspace(1) %sym1, ptr addrspace(1) %sym2, ptr addrspace(1) %sym3, ptr addrspace(1) %sym4, ptr addrspace(1) %sym5, ptr addrspace(1) %sym6, ptr addrspace(1) %sym7)\n\
         \x20 %tp_mysym = getelementptr inbounds i8, ptr addrspace(1) %tp_mysym_b, i64 %tp_slot_off\n\
         \x20 %tp_s1_tid64 = zext i32 %tp_tid to i64\n\
         \x20 %tp_s1_i0 = add i64 %tp_r0, %tp_s1_tid64\n\
         \x20 br label %tp_cp_loop\n\
         tp_cp_loop:\n\
         \x20 %tp_ci = phi i64 [ %tp_s1_i0, %tp_ep_sync ], [ %tp_ci_next, %tp_cp_body ]\n\
         \x20 %tp_cok = icmp ult i64 %tp_ci, %tp_r1\n\
         \x20 br i1 %tp_cok, label %tp_cp_body, label %tp_b1\n\
         tp_cp_body:\n\
         \x20 %tp_csp = getelementptr inbounds {ty}, ptr addrspace(1) %send_ptr, i64 %tp_ci\n\
         \x20 %tp_cdp = getelementptr inbounds {ty}, ptr addrspace(1) %tp_mysym, i64 %tp_ci\n\
         \x20 %tp_cval = load {ty}, ptr addrspace(1) %tp_csp, align {}\n\
         \x20 store {ty} %tp_cval, ptr addrspace(1) %tp_cdp, align {}, !nontemporal !0\n\
         \x20 %tp_ci_next = add i64 %tp_ci, 256\n\
         \x20 br label %tp_cp_loop\n\
         tp_b1:",
        dt.elem_bytes(),
        dt.elem_bytes()
    );
    emit_xgmi_wg_barrier_uncached(out, "tp", "b1", CTRL_TP_FLAG1_BASE, "%tp_epoch", true);
    out.push_str("  br label %tp_s2_entry\ntp_s2_entry:\n");
    emit_tp_stage2_and_3(out, "tp", dt, "%count", "%tp_r0", "%tp_r1", wave_size);
    out.push_str("  ret void\n}\n\n");
}

fn emit_wave_f32_sum_reduce(out: &mut String, pfx: &str, _tid_var: &str, val: &str, wave_size: u32) -> String {
    let mut cur = val.to_owned();
    let swizzles: &[u32] = &[0x041F, 0x081F, 0x101F, 0x201F, 0x401F];
    for (step, &mask) in swizzles.iter().enumerate() {
        let b = format!("%{pfx}_b{step}");
        let sw = format!("%{pfx}_sw{step}");
        let sf = format!("%{pfx}_sf{step}");
        let nx = format!("%{pfx}_nx{step}");
        let _ = writeln!(
            out,
            "  {b} = bitcast float {cur} to i32\n\
             \x20 {sw} = call i32 @llvm.amdgcn.ds.swizzle(i32 {b}, i32 {mask})\n\
             \x20 {sf} = bitcast i32 {sw} to float\n\
             \x20 {nx} = fadd float {cur}, {sf}"
        );
        cur = nx;
    }
    if wave_size == 64 {
        // Cross-half-wave via `ds_bpermute`: lane 0 reads lane 32 (byte offset 32 * 4 = 128) with zero LDS/barrier!
        let _ = writeln!(
            out,
            "  %{pfx}_b32 = bitcast float {cur} to i32\n\
             \x20 %{pfx}_p32 = call i32 @llvm.amdgcn.ds.bpermute(i32 128, i32 %{pfx}_b32)\n\
             \x20 %{pfx}_f32 = bitcast i32 %{pfx}_p32 to float\n\
             \x20 %{pfx}_wsum = fadd float {cur}, %{pfx}_f32"
        );
        format!("%{pfx}_wsum")
    } else {
        cur
    }
}

fn emit_gemv_ar_res_rmsnorm_kernel(out: &mut String, dt: ElemDtype, wave_size: u32) {
    let kname = format!("amda_nccl_xgmi_gemv_ar_res_rmsnorm_{}", dt.suffix());
    let sym_sig = emit_peer_args_sig("sym");
    let ctrl_sig = emit_ctrl_args_sig();
    let ty = dt.mem_ty();
    let wave_shift = if wave_size == 64 { 6 } else { 5 };
    let waves_per_wg = NCCL_XGMI_BLOCK_THREADS / wave_size;
    let lane_mask = wave_size - 1;
    let vec_step = u64::from(wave_size) * u64::from(dt.elems_per_vec16()); // elements per vectorized wave step

    let _ = writeln!(
        out,
        "define amdgpu_kernel void @{kname}(\
         ptr addrspace(1) readonly %W_ptr, ptr addrspace(1) readonly %X_ptr, \
         ptr addrspace(1) %ar_out_ptr, ptr addrspace(1) readonly %residual_ptr, \
         ptr addrspace(1) %hidden_out_ptr, ptr addrspace(1) readonly %weight_ptr, \
         ptr addrspace(1) %norm_out_ptr, \
         {sym_sig}, {ctrl_sig}, \
         i32 %rank, i32 %nranks, i32 %m_rows, i32 %k_cols, \
         i32 %op_flags, i64 %slot_stride_bytes, float %eps) #0 {{\n\
         entry:"
    );
    emit_epoch_prologue(out, "gtp", CTRL_TP_EPOCH_BASE);
    let _ = writeln!(
        out,
        "  %gtp_sub_ep = sub i32 %gtp_epoch, 1\n\
         \x20 %gtp_slot = and i32 %gtp_sub_ep, 3\n\
         \x20 %gtp_slot64 = zext i32 %gtp_slot to i64\n\
         \x20 %gtp_slot_off = mul i64 %gtp_slot64, %slot_stride_bytes\n\
         \x20 %gtp_m64 = zext i32 %m_rows to i64\n\
         \x20 %gtp_k64 = zext i32 %k_cols to i64\n\
         \x20 %gtp_wg64 = zext i32 %gtp_wg to i64\n\
         \x20 %gtp_wg1 = add i64 %gtp_wg64, 1\n\
         \x20 %gtp_r0_n = mul i64 %gtp_wg64, %gtp_m64\n\
         \x20 %gtp_r0 = udiv i64 %gtp_r0_n, 64\n\
         \x20 %gtp_r1_n = mul i64 %gtp_wg1, %gtp_m64\n\
         \x20 %gtp_r1 = udiv i64 %gtp_r1_n, 64\n\
         \x20 %gtp_mysym_b = call ptr addrspace(1) @__amda_sel8(i32 %rank, ptr addrspace(1) %sym0, ptr addrspace(1) %sym1, ptr addrspace(1) %sym2, ptr addrspace(1) %sym3, ptr addrspace(1) %sym4, ptr addrspace(1) %sym5, ptr addrspace(1) %sym6, ptr addrspace(1) %sym7)\n\
         \x20 %gtp_mysym = getelementptr inbounds i8, ptr addrspace(1) %gtp_mysym_b, i64 %gtp_slot_off\n\
         \x20 %gtp_wave = lshr i32 %gtp_tid, {wave_shift}\n\
         \x20 %gtp_lane = and i32 %gtp_tid, {lane_mask}\n\
         \x20 %gtp_wave64 = zext i32 %gtp_wave to i64\n\
         \x20 %gtp_lane64 = zext i32 %gtp_lane to i64\n\
         \x20 %gtp_lvec_off = mul i64 %gtp_lane64, 8\n\
         \x20 %gtp_k_vec_end = and i64 %gtp_k64, -512\n\
         \x20 %gtp_row0 = add i64 %gtp_r0, %gtp_wave64\n\
         \x20 br label %gtp_row_loop\n\
         gtp_row_loop:\n\
         \x20 %gtp_row = phi i64 [ %gtp_row0, %gtp_ep_sync ], [ %gtp_row_next, %gtp_row_done ]\n\
         \x20 %gtp_row_ok = icmp ult i64 %gtp_row, %gtp_r1\n\
         \x20 br i1 %gtp_row_ok, label %gtp_row_init, label %gtp_b1\n\
         gtp_row_init:\n\
         \x20 %gtp_woff = mul i64 %gtp_row, %gtp_k64\n\
         \x20 %gtp_wrow = getelementptr inbounds {ty}, ptr addrspace(1) %W_ptr, i64 %gtp_woff\n\
         \x20 %gtp_kv0 = add i64 0, %gtp_lvec_off\n\
         \x20 br label %gtp_kvec_loop\n\
         gtp_kvec_loop:\n\
         \x20 %gtp_kv = phi i64 [ %gtp_kv0, %gtp_row_init ], [ %gtp_kv_next, %gtp_kvec_body ]\n\
         \x20 %gtp_ka0 = phi float [ 0.000000e+00, %gtp_row_init ], [ %gtp_kn0, %gtp_kvec_body ]\n\
         \x20 %gtp_ka1 = phi float [ 0.000000e+00, %gtp_row_init ], [ %gtp_kn1, %gtp_kvec_body ]\n\
         \x20 %gtp_ka2 = phi float [ 0.000000e+00, %gtp_row_init ], [ %gtp_kn2, %gtp_kvec_body ]\n\
         \x20 %gtp_ka3 = phi float [ 0.000000e+00, %gtp_row_init ], [ %gtp_kn3, %gtp_kvec_body ]\n\
         \x20 %gtp_kv_ok = icmp ult i64 %gtp_kv, %gtp_k_vec_end\n\
         \x20 br i1 %gtp_kv_ok, label %gtp_kvec_body, label %gtp_ktail_pre\n\
         gtp_kvec_body:\n\
         \x20 %gtp_wp = getelementptr inbounds {ty}, ptr addrspace(1) %gtp_wrow, i64 %gtp_kv\n\
         \x20 %gtp_xp = getelementptr inbounds {ty}, ptr addrspace(1) %X_ptr, i64 %gtp_kv\n\
         \x20 %gtp_wv4 = load <4 x i32>, ptr addrspace(1) %gtp_wp, align 16\n\
         \x20 %gtp_xv4 = load <4 x i32>, ptr addrspace(1) %gtp_xp, align 16\n\
         \x20 %gtp_wf8 = call <8 x float> {}(<4 x i32> %gtp_wv4)\n\
         \x20 %gtp_xf8 = call <8 x float> {}(<4 x i32> %gtp_xv4)",
        if dt == ElemDtype::F16 {
            "@__amda_unpack_vec16_f16"
        } else {
            "@__amda_unpack_vec16_bf16"
        },
        if dt == ElemDtype::F16 {
            "@__amda_unpack_vec16_f16"
        } else {
            "@__amda_unpack_vec16_bf16"
        }
    );
    for idx in 0..4 {
        let idx_hi = idx + 4;
        let _ = writeln!(
            out,
            "  %gtp_we{idx} = extractelement <8 x float> %gtp_wf8, i32 {idx}\n\
             \x20 %gtp_xe{idx} = extractelement <8 x float> %gtp_xf8, i32 {idx}\n\
             \x20 %gtp_km{idx} = call float @llvm.fma.f32(float %gtp_we{idx}, float %gtp_xe{idx}, float %gtp_ka{idx})\n\
             \x20 %gtp_we{idx_hi} = extractelement <8 x float> %gtp_wf8, i32 {idx_hi}\n\
             \x20 %gtp_xe{idx_hi} = extractelement <8 x float> %gtp_xf8, i32 {idx_hi}\n\
             \x20 %gtp_kn{idx} = call float @llvm.fma.f32(float %gtp_we{idx_hi}, float %gtp_xe{idx_hi}, float %gtp_km{idx})"
        );
    }
    let _ = writeln!(
        out,
        "  %gtp_kv_next = add i64 %gtp_kv, {vec_step}\n\
         \x20 br label %gtp_kvec_loop\n\
         gtp_ktail_pre:\n\
         \x20 %gtp_k01 = fadd float %gtp_ka0, %gtp_ka1\n\
         \x20 %gtp_k23 = fadd float %gtp_ka2, %gtp_ka3\n\
         \x20 %gtp_kacc = fadd float %gtp_k01, %gtp_k23\n\
         \x20 %gtp_ks0 = add i64 %gtp_k_vec_end, %gtp_lane64\n\
         \x20 br label %gtp_ktail_loop\n\
         gtp_ktail_loop:\n\
         \x20 %gtp_ks = phi i64 [ %gtp_ks0, %gtp_ktail_pre ], [ %gtp_ks_next, %gtp_ktail_body ]\n\
         \x20 %gtp_tacc = phi float [ %gtp_kacc, %gtp_ktail_pre ], [ %gtp_tacc_next, %gtp_ktail_body ]\n\
         \x20 %gtp_ks_ok = icmp ult i64 %gtp_ks, %gtp_k64\n\
         \x20 br i1 %gtp_ks_ok, label %gtp_ktail_body, label %gtp_wred\n\
         gtp_ktail_body:\n\
         \x20 %gtp_wsp = getelementptr inbounds {ty}, ptr addrspace(1) %gtp_wrow, i64 %gtp_ks\n\
         \x20 %gtp_xsp = getelementptr inbounds {ty}, ptr addrspace(1) %X_ptr, i64 %gtp_ks"
    );
    emit_scalar_load_f32(out, "%gtp_ws", "%gtp_wsp", dt);
    emit_scalar_load_f32(out, "%gtp_xs", "%gtp_xsp", dt);
    let _ = writeln!(
        out,
        "  %gtp_tacc_next = call float @llvm.fma.f32(float %gtp_ws, float %gtp_xs, float %gtp_tacc)\n\
         \x20 %gtp_ks_next = add i64 %gtp_ks, {wave_size}\n\
         \x20 br label %gtp_ktail_loop\n\
         gtp_wred:"
    );
    if wave_size == 64 {
        // Wave64 cross-half-wave uses `ds_bpermute` (no `s.barrier()` needed inside wave-divergent loop).
    }
    let wsum = emit_wave_f32_sum_reduce(out, "gwr", "%gtp_tid", "%gtp_tacc", wave_size);
    let _ = writeln!(
        out,
        "  %gtp_lane0 = icmp eq i32 %gtp_lane, 0\n\
         \x20 br i1 %gtp_lane0, label %gtp_st_sym, label %gtp_row_done\n\
         gtp_st_sym:\n\
         \x20 %gtp_sym_p = getelementptr inbounds {ty}, ptr addrspace(1) %gtp_mysym, i64 %gtp_row"
    );
    emit_scalar_store_f32_ex(out, &wsum, "%gtp_sym_p", "gtp_wsym", dt, true);
    let _ = writeln!(
        out,
        "  br label %gtp_row_done\n\
         gtp_row_done:\n\
         \x20 %gtp_row_next = add i64 %gtp_row, {waves_per_wg}\n\
         \x20 br label %gtp_row_loop\n\
         gtp_b1:"
    );
    // Note on vec_step if wave_size == 32: 32 * 8 = 256 elements (vs 512 on Wave64). Wait! Notice line above used `and i64 %gtp_k64, -512`!
    // Let's fix `-512` to `-(vec_step as i64)` so Wave32 (`-256`) and Wave64 (`-512`) are both exact!
    emit_xgmi_wg_barrier_uncached(out, "gtp", "b1", CTRL_TP_FLAG1_BASE, "%gtp_epoch", true);
    out.push_str("  br label %gtp_s2_entry\ngtp_s2_entry:\n");
    emit_tp_stage2_and_3(out, "gtp", dt, "%gtp_m64", "%gtp_r0", "%gtp_r1", wave_size);
    out.push_str("  ret void\n}\n\n");

    // Note: fix the wave_size=32 k_vec_end mask above by replacing `-512` in this block when wave_size != 64:
    if wave_size == 32 {
        let neg = -(vec_step as i64);
        let marker = "%gtp_k_vec_end = and i64 %gtp_k64, -512";
        if let Some(pos) = out.rfind(&marker) {
            out.replace_range(
                pos..pos + marker.len(),
                &format!("%gtp_k_vec_end = and i64 %gtp_k64, {neg}"),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Compiler;

    #[test]
    fn nccl_xgmi_ir_compiles_with_zero_scratch_on_gfx942() {
        let _env_lock = crate::llvm_toolchain::read_external_llvm_env_lock();
        let ir = emit_nccl_xgmi_llvm_ir(IsaTarget::Gfx942);
        assert!(ir.contains("amda_nccl_xgmi_oneshot_f16"));
        assert!(ir.contains("amda_nccl_xgmi_twoshot_bf16"));
        assert!(ir.contains("amda_nccl_xgmi_allgather_b128"));
        assert!(ir.contains("amda_nccl_xgmi_reducescatter_f32"));
        assert!(ir.contains("amda_nccl_xgmi_gemv_ar_res_rmsnorm_f16"));
        if !crate::cache::tier1_has_external_llvm() {
            return;
        }
        let compiler = Compiler::with_cache_dir(None);
        let art = compiler
            .compile_nccl_xgmi_module(IsaTarget::Gfx942)
            .expect("compile_nccl_xgmi_module gfx942 must succeed");
        let parsed = amda_elf::parse_hsaco(&art.hsaco).expect("parse nccl_xgmi hsaco");
        assert_eq!(parsed.kernels.len(), NCCL_XGMI_KERNEL_COUNT);
        for k in &parsed.kernels {
            assert_eq!(
                k.private_segment_fixed_size, 0,
                "kernel {} has scratch_bytes={}",
                k.name, k.private_segment_fixed_size
            );
            assert!(
                k.kernarg_segment_size <= 256,
                "kernel {} pulled in COv5 implicit kernarg block (kernarg_segment_size={})",
                k.name,
                k.kernarg_segment_size
            );
        }
        let mut disasm_cmd = std::process::Command::new("llvm-objdump");
        disasm_cmd
            .arg("-d")
            .arg("--mcpu=gfx942")
            .arg("-");
        disasm_cmd
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        if let Ok(mut child) = disasm_cmd.spawn() {
            use std::io::Write;
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(&art.hsaco);
            }
            if let Ok(out) = child.wait_with_output() {
                if out.status.success() {
                    let disasm = String::from_utf8_lossy(&out.stdout);
                    for sym in ["amda_nccl_xgmi_oneshot_f16", "amda_nccl_xgmi_twoshot_f16"] {
                        let start = disasm
                            .find(&format!("<{sym}>:"))
                            .unwrap_or_else(|| panic!("missing disassembly symbol {sym}"));
                        let tail = &disasm[start..];
                        let body = tail
                            .find("\n\n")
                            .map_or(tail, |end| &tail[..end]);
                        assert!(
                            body.contains("global_load_dwordx4"),
                            "{sym} missing global_load_dwordx4 in gfx942 ISA"
                        );
                        assert!(
                            body.contains("buffer_wbl2") || body.contains("buffer_inv"),
                            "{sym} missing system cache fence (buffer_wbl2/buffer_inv) in gfx942 ISA"
                        );
                    }
                }
            }
        }
    }
}
