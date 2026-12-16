//! Generated high-throughput PTX GEMM kernels for `libamda_cublas`.
//!
//! Three kernel families are generated at first use:
//!
//! * `amda_gemm_tiled_{f32,f16,bf16}` — 64x64 output tile per 256-thread workgroup, K step 16.
//!   Both operand tiles are staged through padded LDS (`[16][65]` f32, bank-conflict free for
//!   transposed and non-transposed fills) with operand-layout-aware coalesced global loads, and
//!   every thread accumulates a 4x4 register block (rows `tm + 16*i`, cols `tn + 16*j`). They share
//!   the 16/17-parameter ABI of the baseline `amda_gemm_*` kernels.
//! * `amda_gemv_tn_{f32,f16,bf16}` — skinny `OP_T x OP_N` products with `n <= 8` (the shape of
//!   llama.cpp's short-prompt / small-batch `cublasGemmEx` calls). One 32-lane warp owns one
//!   output row: lanes stride the contiguous K dimension of both operands (fully coalesced) and
//!   finish with a butterfly `shfl.sync` reduction. Same ABI as the tiled kernels.
//! * `amda_gemm_lt_{a}_{b}` — the cuBLASLt family: the tiled GEMM extended with FP8 operands
//!   (`CUDA_R_8F_E4M3` = OCP `e4m3fn`, bias 7; `CUDA_R_8F_E5M2`, bias 15) decoded bit-exactly to
//!   f32 during the LDS fill, per-tensor `A`/`B` scale pointers folded into `alpha`, and a fused
//!   epilogue `D = act(alpha*A*B + beta*C + bias)` (`RELU` / tanh-`GELU`, row- or column-indexed
//!   f32/f16/bf16 bias) storing f16, f32, or bf16 output. The ABI appends
//!   `(out_kind, bias_ptr, a_scale_ptr, b_scale_ptr, flags)` to the 16 common parameters.

use std::fmt::Write as _;
use std::sync::OnceLock;

/// Maximum `n` routed to the warp-per-row GEMV kernels.
pub const GEMV_MAX_N: u32 = 8;
/// Output rows computed per GEMV workgroup (8 warps x 1 row).
pub const GEMV_ROWS_PER_BLOCK: u32 = 8;
/// Output tile edge of the LDS-tiled GEMM kernels.
pub const TILE_MN: u32 = 64;
/// Threads per workgroup for all kernel families.
pub const FAST_BLOCK_THREADS: u32 = 256;

/// Kernel names exported by [`fast_gemm_kernels_ptx`].
pub const TILED_F32: &str = "amda_gemm_tiled_f32";
pub const TILED_F32_SPLITK: &str = "amda_gemm_tiled_f32_splitk";
pub const TILED_F16: &str = "amda_gemm_tiled_f16";
pub const TILED_BF16: &str = "amda_gemm_tiled_bf16";
pub const GEMV_TN_F32: &str = "amda_gemv_tn_f32";
pub const GEMV_TN_F16: &str = "amda_gemv_tn_f16";
pub const GEMV_TN_BF16: &str = "amda_gemv_tn_bf16";
pub const FLASH_ATTN_PTX_F16: &str = "amda_flash_attn_ptx_f16";
pub const Q4_GEMV_PTX_F32: &str = "amda_gemv_q4_0_f32_ptx";

/// Standalone barrier-free 1-warp (`block = [32, 1, 1]`) PTX `Q4_0 × F32 -> F32` GEMV kernel
/// (used on `MockBackend`, Tier 0 zero-LLVM mode, and Wave64 `2×32 -> 64` warp-packing tests).
pub const Q4_GEMV_PTX_MODULE: &str = concat!(
    ".version 7.8\n",
    ".target sm_80\n",
    ".address_size 64\n\n",
    ".visible .entry amda_gemv_q4_0_f32_ptx(\n",
    "    .param .u64 W_ptr,\n",
    "    .param .u64 X_ptr,\n",
    "    .param .u64 Y_ptr,\n",
    "    .param .u32 rows,\n",
    "    .param .u32 cols\n",
    ") {\n",
    "    .reg .pred %p<5>;\n",
    "    .reg .b16 %h<2>;\n",
    "    .reg .f32 %f<8>;\n",
    "    .reg .b32 %r<16>;\n",
    "    .reg .b64 %rd<16>;\n\n",
    "    mov.u32 %r1, %ctaid.x;\n",
    "    mov.u32 %r2, %tid.x;\n",
    "    ld.param.u32 %r3, [rows];\n",
    "    setp.ge.u32 %p1, %r1, %r3;\n",
    "    @%p1 bra $L_Q4_EXIT;\n\n",
    "    ld.param.u64 %rd1, [W_ptr];\n",
    "    ld.param.u64 %rd2, [X_ptr];\n",
    "    ld.param.u64 %rd3, [Y_ptr];\n",
    "    ld.param.u32 %r4, [cols];\n",
    "    cvta.to.global.u64 %rd1, %rd1;\n",
    "    cvta.to.global.u64 %rd2, %rd2;\n",
    "    cvta.to.global.u64 %rd3, %rd3;\n\n",
    "    shr.u32 %r5, %r4, 5;\n",
    "    and.b32 %r6, %r2, 15;\n",
    "    add.u32 %r7, %r6, 2;\n",
    "    cvt.u64.u32 %rd4, %r7;\n",
    "    setp.ge.u32 %p2, %r2, 16;\n",
    "    cvt.u64.u32 %rd5, %r1;\n",
    "    cvt.u64.u32 %rd6, %r5;\n",
    "    mul.lo.u64 %rd7, %rd5, %rd6;\n",
    "    mov.f32 %f1, 0f00000000;\n",
    "    mov.u32 %r8, 0;\n\n",
    "$L_Q4_LOOP:\n",
    "    setp.ge.u32 %p3, %r8, %r5;\n",
    "    @%p3 bra $L_Q4_REDUCE;\n",
    "    cvt.u64.u32 %rd8, %r8;\n",
    "    add.u64 %rd9, %rd7, %rd8;\n",
    "    mul.lo.u64 %rd9, %rd9, 18;\n",
    "    add.u64 %rd10, %rd1, %rd9;\n",
    "    ld.global.f16 %h0, [%rd10];\n",
    "    cvt.f32.f16 %f2, %h0;\n",
    "    add.u64 %rd11, %rd10, %rd4;\n",
    "    ld.global.u8 %r9, [%rd11];\n",
    "    @%p2 shr.u32 %r9, %r9, 4;\n",
    "    and.b32 %r9, %r9, 15;\n",
    "    sub.s32 %r9, %r9, 8;\n",
    "    cvt.rn.f32.s32 %f3, %r9;\n",
    "    shl.b32 %r10, %r8, 5;\n",
    "    add.u32 %r10, %r10, %r2;\n",
    "    mul.wide.u32 %rd12, %r10, 4;\n",
    "    add.u64 %rd12, %rd2, %rd12;\n",
    "    ld.global.f32 %f4, [%rd12];\n",
    "    mul.f32 %f5, %f3, %f4;\n",
    "    fma.rn.f32 %f1, %f2, %f5, %f1;\n",
    "    add.u32 %r8, %r8, 1;\n",
    "    bra $L_Q4_LOOP;\n\n",
    "$L_Q4_REDUCE:\n",
    "    shfl.sync.bfly.b32 %f6, %f1, 16, 31, 0xffffffff;\n",
    "    add.f32 %f1, %f1, %f6;\n",
    "    shfl.sync.bfly.b32 %f6, %f1, 8, 31, 0xffffffff;\n",
    "    add.f32 %f1, %f1, %f6;\n",
    "    shfl.sync.bfly.b32 %f6, %f1, 4, 31, 0xffffffff;\n",
    "    add.f32 %f1, %f1, %f6;\n",
    "    shfl.sync.bfly.b32 %f6, %f1, 2, 31, 0xffffffff;\n",
    "    add.f32 %f1, %f1, %f6;\n",
    "    shfl.sync.bfly.b32 %f6, %f1, 1, 31, 0xffffffff;\n",
    "    add.f32 %f1, %f1, %f6;\n",
    "    setp.eq.u32 %p4, %r2, 0;\n",
    "    mul.wide.u32 %rd13, %r1, 4;\n",
    "    add.u64 %rd13, %rd3, %rd13;\n",
    "    @%p4 st.global.f32 [%rd13], %f1;\n",
    "$L_Q4_EXIT:\n",
    "    ret;\n",
    "}\n\0"
);

/// `out_kind` values for the cuBLASLt kernel family.
pub const LT_OUT_F16: u32 = 0;
pub const LT_OUT_F32: u32 = 1;
pub const LT_OUT_BF16: u32 = 2;

/// `flags` bit layout for the cuBLASLt kernel family.
pub const LT_FLAG_RELU: u32 = 1;
pub const LT_FLAG_GELU: u32 = 2;
pub const LT_FLAG_BIAS: u32 = 1 << 4;
/// Bias element type in bits 5..6: `0` = f32, `1` = f16, `2` = bf16.
pub const LT_FLAG_BIAS_TYPE_SHIFT: u32 = 5;
/// Bias is indexed by output column instead of output row (row-major cuBLASLt layouts).
pub const LT_FLAG_BIAS_BY_COL: u32 = 1 << 7;

/// Element types understood by the generated loaders.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LtElem {
    F32,
    F16,
    Bf16,
    /// OCP / NVIDIA `e4m3fn` (bias 7, no infinities, max 448).
    E4m3,
    /// IEEE-style `e5m2` (bias 15, with infinities / NaN).
    E5m2,
}

impl LtElem {
    const fn suffix(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::E4m3 => "e4m3",
            Self::E5m2 => "e5m2",
        }
    }

    const fn elem_shift(self) -> u32 {
        match self {
            Self::F32 => 2,
            Self::F16 | Self::Bf16 => 1,
            Self::E4m3 | Self::E5m2 => 0,
        }
    }

    /// Emits a (predicated) element load decoded into f32 register `dst`.
    ///
    /// When `guard` is non-empty, `dst` must already hold the out-of-bounds value (zero); FP8
    /// decodes run unconditionally on a zero-initialized byte so guarded-off lanes decode to 0.
    fn load(self, out: &mut String, guard: &str, dst: &str, addr: &str) {
        match self {
            Self::F32 => {
                let _ = writeln!(out, "    {guard}ld.global.f32 {dst}, [{addr}];");
            }
            Self::F16 => {
                let _ = writeln!(out, "    {guard}ld.global.f16 %h0, [{addr}];");
                let _ = writeln!(out, "    {guard}cvt.f32.f16 {dst}, %h0;");
            }
            Self::Bf16 => {
                let _ = writeln!(out, "    {guard}ld.global.bf16 %h0, [{addr}];");
                let _ = writeln!(out, "    {guard}cvt.f32.bf16 {dst}, %h0;");
            }
            Self::E4m3 | Self::E5m2 => {
                // bits = sign<<31 | (exp + rebias)<<23 | mant<<(23 - mbits); subnormals = mant * 2^-k.
                let (eshift, emask, mmask, rebias, mshift, sub_scale) = if self == Self::E4m3 {
                    (3, 15, 7, 120, 20, "0f3B000000") // 2^-9
                } else {
                    (2, 31, 3, 112, 21, "0f37800000") // 2^-16
                };
                let _ = write!(
                    out,
                    "    mov.u32 %r50, 0;\n    {guard}ld.global.u8 %r50, [{addr}];\n    \
                     shr.u32 %r51, %r50, {eshift};\n    and.b32 %r51, %r51, {emask};\n    \
                     and.b32 %r52, %r50, {mmask};\n    and.b32 %r53, %r50, 128;\n    shl.b32 %r53, %r53, 24;\n    \
                     add.u32 %r54, %r51, {rebias};\n    shl.b32 %r54, %r54, 23;\n    shl.b32 %r55, %r52, {mshift};\n    \
                     or.b32 %r54, %r54, %r55;\n    or.b32 %r54, %r54, %r53;\n    mov.b32 %f40, %r54;\n    \
                     cvt.rn.f32.u32 %f41, %r52;\n    mul.f32 %f41, %f41, {sub_scale};\n    \
                     setp.ne.u32 %p16, %r53, 0;\n    @%p16 neg.f32 %f41, %f41;\n    \
                     setp.eq.u32 %p16, %r51, 0;\n    @%p16 mov.f32 %f40, %f41;\n"
                );
                if self == Self::E4m3 {
                    // OCP e4m3fn: exp == 15 && mant == 7 (0x7F / 0xFF) is quiet NaN.
                    out.push_str(
                        "    and.b32 %r55, %r50, 127;\n    setp.eq.u32 %p16, %r55, 127;\n    \
                         @%p16 mov.b32 %f40, 2143289344;\n",
                    );
                } else {
                    // exp == 31 encodes Inf (mant == 0) / NaN: force the f32 exponent to all ones.
                    out.push_str(
                        "    setp.eq.u32 %p16, %r51, 31;\n    @%p16 or.b32 %r54, %r54, 2139095040;\n    \
                         @%p16 mov.b32 %f40, %r54;\n",
                    );
                }
                let _ = writeln!(out, "    mov.f32 {dst}, %f40;");
            }
        }
    }
}

/// Output conventions of a generated kernel.
#[derive(Clone, Copy, PartialEq, Eq)]
enum OutMode {
    /// FP32 base kernel: always f32 output.
    F32Only,
    /// FP16 base kernel: `out_is_f32` selects f32, otherwise f16.
    F16OrF32,
    /// BF16 base kernel: `out_is_f32` selects f32, otherwise bf16.
    Bf16OrF32,
    /// cuBLASLt kernel: `out_kind` selects f16 / f32 / bf16 and the epilogue `flags` apply.
    Lt,
}

const COMMON_PARAMS: &str = "    .param .u64 A_ptr,\n    .param .u64 B_ptr,\n    .param .u64 C_ptr,\n    \
     .param .u32 m,\n    .param .u32 n,\n    .param .u32 k,\n    .param .u32 lda,\n    \
     .param .u32 ldb,\n    .param .u32 ldc,\n    .param .u64 stride_a,\n    \
     .param .u64 stride_b,\n    .param .u64 stride_c,\n    .param .u32 trans_a,\n    \
     .param .u32 trans_b,\n    .param .f32 alpha,\n    .param .f32 beta";

fn emit_header(out: &mut String, name: &str, mode: OutMode) {
    let _ = writeln!(out, ".visible .entry {name}(");
    out.push_str(COMMON_PARAMS);
    match mode {
        OutMode::F32Only => out.push_str("\n)\n"),
        OutMode::F16OrF32 | OutMode::Bf16OrF32 => out.push_str(",\n    .param .u32 out_is_f32\n)\n"),
        OutMode::Lt => out.push_str(
            ",\n    .param .u32 out_kind,\n    .param .u64 bias_ptr,\n    .param .u64 a_scale_ptr,\n    \
             .param .u64 b_scale_ptr,\n    .param .u32 flags\n)\n",
        ),
    }
}

const REG_DECLS: &str = "    .reg .pred %p<20>;\n    .reg .b16 %h<4>;\n    .reg .f32 %f<48>;\n    \
     .reg .b32 %r<64>;\n    .reg .b64 %rd<48>;\n";

/// Common prologue: parameters, global pointers, batch offsets, and output-type predicates.
///
/// Register map: `%rd4/5/6` = A/B/C global, `%r1..%r6` = m,n,k,lda,ldb,ldc, `%rd15/16/17` =
/// batch element offsets, `%r10/%r11` = trans flags, `%f1/%f2` = alpha/beta, `%p7` = beta==0,
/// `%p8` = f32 output, `%p9` = bf16 output (else f16). Lt kernels additionally set `%rd8` =
/// bias pointer, `%p10` = has bias, `%p11`/`%p12` = f16/bf16 bias, `%p13` = bias by column,
/// `%p14` = ReLU, `%p15` = GELU, and fold `*a_scale * *b_scale` into `%f1`.
fn emit_prologue(out: &mut String, mode: OutMode) {
    out.push_str(
        "    ld.param.u64 %rd1, [A_ptr];\n    ld.param.u64 %rd2, [B_ptr];\n    \
         ld.param.u64 %rd3, [C_ptr];\n    ld.param.u32 %r1, [m];\n    ld.param.u32 %r2, [n];\n    \
         ld.param.u32 %r3, [k];\n    ld.param.u32 %r4, [lda];\n    ld.param.u32 %r5, [ldb];\n    \
         ld.param.u32 %r6, [ldc];\n    ld.param.u64 %rd12, [stride_a];\n    \
         ld.param.u64 %rd13, [stride_b];\n    ld.param.u64 %rd14, [stride_c];\n    \
         ld.param.u32 %r10, [trans_a];\n    ld.param.u32 %r11, [trans_b];\n    \
         ld.param.f32 %f1, [alpha];\n    ld.param.f32 %f2, [beta];\n    mov.u32 %r8, 0;\n",
    );
    match mode {
        OutMode::F32Only => out.push_str(
            "    mov.u32 %r9, 1;\n    setp.ne.u32 %p8, %r9, 0;\n    setp.ne.u32 %p9, %r8, 0;\n",
        ),
        OutMode::F16OrF32 => out.push_str(
            "    ld.param.u32 %r9, [out_is_f32];\n    setp.ne.u32 %p8, %r9, 0;\n    setp.ne.u32 %p9, %r8, 0;\n",
        ),
        OutMode::Bf16OrF32 => out.push_str(
            "    ld.param.u32 %r9, [out_is_f32];\n    setp.ne.u32 %p8, %r9, 0;\n    setp.eq.u32 %p9, %r9, 0;\n",
        ),
        OutMode::Lt => {
            let _ = write!(
                out,
                "    ld.param.u32 %r9, [out_kind];\n    setp.eq.u32 %p8, %r9, {LT_OUT_F32};\n    \
                 setp.eq.u32 %p9, %r9, {LT_OUT_BF16};\n    ld.param.u64 %rd8, [bias_ptr];\n    \
                 ld.param.u64 %rd9, [a_scale_ptr];\n    ld.param.u64 %rd10, [b_scale_ptr];\n    \
                 ld.param.u32 %r7, [flags];\n    cvta.to.global.u64 %rd8, %rd8;\n    \
                 setp.ne.u64 %p10, %rd9, 0;\n    cvta.to.global.u64 %rd9, %rd9;\n    \
                 @%p10 ld.global.f32 %f9, [%rd9];\n    @%p10 mul.f32 %f1, %f1, %f9;\n    \
                 setp.ne.u64 %p10, %rd10, 0;\n    cvta.to.global.u64 %rd10, %rd10;\n    \
                 @%p10 ld.global.f32 %f9, [%rd10];\n    @%p10 mul.f32 %f1, %f1, %f9;\n    \
                 and.b32 %r56, %r7, {LT_FLAG_BIAS};\n    setp.ne.u32 %p10, %r56, 0;\n    \
                 shr.u32 %r56, %r7, {LT_FLAG_BIAS_TYPE_SHIFT};\n    and.b32 %r56, %r56, 3;\n    \
                 setp.eq.u32 %p11, %r56, 1;\n    setp.eq.u32 %p12, %r56, 2;\n    \
                 and.b32 %r56, %r7, {LT_FLAG_BIAS_BY_COL};\n    setp.ne.u32 %p13, %r56, 0;\n    \
                 and.b32 %r56, %r7, 15;\n    setp.eq.u32 %p14, %r56, {LT_FLAG_RELU};\n    \
                 setp.eq.u32 %p15, %r56, {LT_FLAG_GELU};\n"
            );
        }
    }
    out.push_str(
        "    cvta.to.global.u64 %rd4, %rd1;\n    cvta.to.global.u64 %rd5, %rd2;\n    \
         cvta.to.global.u64 %rd6, %rd3;\n    mov.u32 %r14, %ctaid.z;\n    \
         cvt.u64.u32 %rd7, %r14;\n    mul.lo.u64 %rd15, %rd7, %rd12;\n    \
         mul.lo.u64 %rd16, %rd7, %rd13;\n    mul.lo.u64 %rd17, %rd7, %rd14;\n    \
         mov.u32 %r15, %tid.x;\n    setp.eq.f32 %p7, %f2, 0f00000000;\n",
    );
}

/// Finalizes `alpha * acc` (already in `%f6`) for C element index `%rd30` (output row `row`,
/// column `col` as u32 registers): adds `beta * C`, applies the Lt epilogue, and stores in the
/// selected output type. Uses `%rd32..%rd36`, `%f7`, `%f8`, `%f42..%f45`, `%h1..%h3`, `%r42`.
fn emit_store(out: &mut String, mode: OutMode, tag: &str, row: &str, col: &str) {
    let _ = write!(
        out,
        "    shl.b64 %rd32, %rd30, 2;\n    add.u64 %rd33, %rd6, %rd32;\n    shl.b64 %rd32, %rd30, 1;\n    \
         add.u64 %rd34, %rd6, %rd32;\n    @%p7 bra $L_NB_{tag};\n    @%p8 bra $L_BF32_{tag};\n    \
         @%p9 bra $L_BBF_{tag};\n    ld.global.f16 %h1, [%rd34];\n    cvt.f32.f16 %f7, %h1;\n    \
         bra $L_BADD_{tag};\n$L_BBF_{tag}:\n    ld.global.bf16 %h1, [%rd34];\n    cvt.f32.bf16 %f7, %h1;\n    \
         bra $L_BADD_{tag};\n$L_BF32_{tag}:\n    ld.global.f32 %f7, [%rd33];\n$L_BADD_{tag}:\n    \
         fma.rn.f32 %f6, %f2, %f7, %f6;\n$L_NB_{tag}:\n"
    );
    if mode == OutMode::Lt {
        let _ = write!(
            out,
            "    @!%p10 bra $L_NOBIAS_{tag};\n    selp.u32 %r42, {col}, {row}, %p13;\n    \
             cvt.u64.u32 %rd35, %r42;\n    @%p11 bra $L_BIH_{tag};\n    @%p12 bra $L_BIB_{tag};\n    \
             shl.b64 %rd36, %rd35, 2;\n    add.u64 %rd36, %rd8, %rd36;\n    ld.global.f32 %f8, [%rd36];\n    \
             bra $L_BIA_{tag};\n$L_BIH_{tag}:\n    shl.b64 %rd36, %rd35, 1;\n    add.u64 %rd36, %rd8, %rd36;\n    \
             ld.global.f16 %h3, [%rd36];\n    cvt.f32.f16 %f8, %h3;\n    bra $L_BIA_{tag};\n$L_BIB_{tag}:\n    \
             shl.b64 %rd36, %rd35, 1;\n    add.u64 %rd36, %rd8, %rd36;\n    ld.global.bf16 %h3, [%rd36];\n    \
             cvt.f32.bf16 %f8, %h3;\n$L_BIA_{tag}:\n    add.f32 %f6, %f6, %f8;\n$L_NOBIAS_{tag}:\n    \
             @%p14 max.f32 %f6, %f6, 0f00000000;\n    @!%p15 bra $L_NOACT_{tag};\n    \
             mul.f32 %f42, %f6, %f6;\n    mul.f32 %f42, %f42, %f6;\n    \
             fma.rn.f32 %f43, %f42, 0f3D372713, %f6;\n    mul.f32 %f43, %f43, 0f3F4C422A;\n    \
             tanh.approx.f32 %f44, %f43;\n    add.f32 %f44, %f44, 0f3F800000;\n    \
             mul.f32 %f45, %f6, 0f3F000000;\n    mul.f32 %f6, %f45, %f44;\n$L_NOACT_{tag}:\n"
        );
    }
    let _ = write!(
        out,
        "    @%p8 bra $L_SF32_{tag};\n    @%p9 bra $L_SBF_{tag};\n    cvt.rn.f16.f32 %h2, %f6;\n    \
         st.global.f16 [%rd34], %h2;\n    bra $L_SD_{tag};\n$L_SBF_{tag}:\n    cvt.rn.bf16.f32 %h2, %f6;\n    \
         st.global.bf16 [%rd34], %h2;\n    bra $L_SD_{tag};\n$L_SF32_{tag}:\n    st.global.f32 [%rd33], %f6;\n\
         $L_SD_{tag}:\n"
    );
}

fn emit_tiled(out: &mut String, name: &str, a: LtElem, b: LtElem, mode: OutMode) {
    emit_header(out, name, mode);
    out.push_str("{\n");
    let _ = writeln!(out, "    .shared .align 4 .b8 {name}_As[4160];");
    let _ = writeln!(out, "    .shared .align 4 .b8 {name}_Bs[4160];");
    out.push_str(REG_DECLS);
    emit_prologue(out, mode);
    let _ = write!(
        out,
        "    mov.u32 %r12, %ctaid.x;\n    shl.b32 %r12, %r12, 6;\n    mov.u32 %r13, %ctaid.y;\n    \
         shl.b32 %r13, %r13, 6;\n    and.b32 %r16, %r15, 15;\n    shr.u32 %r17, %r15, 4;\n    \
         setp.ne.u32 %p2, %r10, 0;\n    setp.ne.u32 %p3, %r11, 0;\n    mov.u32 %r18, {name}_As;\n    \
         mov.u32 %r19, {name}_Bs;\n"
    );
    for acc in 10..26 {
        let _ = writeln!(out, "    mov.f32 %f{acc}, 0f00000000;");
    }
    out.push_str("    mov.u32 %r20, 0;\n$L_KT:\n    setp.ge.u32 %p1, %r20, %r3;\n    @%p1 bra $L_EPI;\n");

    // A tile: 64 rows x 16 k, 4 elements per thread. Non-transposed A is contiguous along rows
    // (row = L & 63), transposed A is contiguous along k (k = L & 15).
    for e in 0..4u32 {
        let _ = write!(
            out,
            "    add.u32 %r21, %r15, {off};\n    and.b32 %r22, %r21, 63;\n    shr.u32 %r23, %r21, 6;\n    \
             shr.u32 %r24, %r21, 4;\n    and.b32 %r25, %r21, 15;\n    selp.u32 %r26, %r24, %r22, %p2;\n    \
             selp.u32 %r27, %r25, %r23, %p2;\n    add.u32 %r28, %r12, %r26;\n    add.u32 %r29, %r20, %r27;\n    \
             setp.lt.u32 %p4, %r28, %r1;\n    @%p4 setp.lt.u32 %p4, %r29, %r3;\n    \
             mul.wide.u32 %rd20, %r29, %r4;\n    cvt.u64.u32 %rd21, %r28;\n    add.u64 %rd22, %rd20, %rd21;\n    \
             mul.wide.u32 %rd23, %r28, %r4;\n    cvt.u64.u32 %rd24, %r29;\n    add.u64 %rd25, %rd23, %rd24;\n    \
             selp.u64 %rd26, %rd25, %rd22, %p2;\n    add.u64 %rd26, %rd26, %rd15;\n    \
             shl.b64 %rd26, %rd26, {es};\n    add.u64 %rd27, %rd4, %rd26;\n    mov.f32 %f5, 0f00000000;\n",
            off = 256 * e,
            es = a.elem_shift()
        );
        a.load(out, "@%p4 ", "%f5", "%rd27");
        out.push_str(
            "    mad.lo.u32 %r30, %r27, 65, %r26;\n    shl.b32 %r30, %r30, 2;\n    \
             add.u32 %r30, %r30, %r18;\n    st.shared.f32 [%r30], %f5;\n",
        );
    }
    // B tile: 16 k x 64 cols. Non-transposed B is contiguous along k (k = L & 15), transposed B
    // is contiguous along columns (col = L & 63).
    for e in 0..4u32 {
        let _ = write!(
            out,
            "    add.u32 %r21, %r15, {off};\n    and.b32 %r22, %r21, 15;\n    shr.u32 %r23, %r21, 4;\n    \
             and.b32 %r24, %r21, 63;\n    shr.u32 %r25, %r21, 6;\n    selp.u32 %r26, %r24, %r23, %p3;\n    \
             selp.u32 %r27, %r25, %r22, %p3;\n    add.u32 %r28, %r13, %r26;\n    add.u32 %r29, %r20, %r27;\n    \
             setp.lt.u32 %p4, %r28, %r2;\n    @%p4 setp.lt.u32 %p4, %r29, %r3;\n    \
             mul.wide.u32 %rd20, %r28, %r5;\n    cvt.u64.u32 %rd21, %r29;\n    add.u64 %rd22, %rd20, %rd21;\n    \
             mul.wide.u32 %rd23, %r29, %r5;\n    cvt.u64.u32 %rd24, %r28;\n    add.u64 %rd25, %rd23, %rd24;\n    \
             selp.u64 %rd26, %rd25, %rd22, %p3;\n    add.u64 %rd26, %rd26, %rd16;\n    \
             shl.b64 %rd26, %rd26, {es};\n    add.u64 %rd27, %rd5, %rd26;\n    mov.f32 %f5, 0f00000000;\n",
            off = 256 * e,
            es = b.elem_shift()
        );
        b.load(out, "@%p4 ", "%f5", "%rd27");
        out.push_str(
            "    mad.lo.u32 %r30, %r27, 65, %r26;\n    shl.b32 %r30, %r30, 2;\n    \
             add.u32 %r30, %r30, %r19;\n    st.shared.f32 [%r30], %f5;\n",
        );
    }
    out.push_str(
        "    bar.sync 0;\n    mov.u32 %r31, 0;\n    shl.b32 %r32, %r16, 2;\n    add.u32 %r32, %r32, %r18;\n    \
         shl.b32 %r33, %r17, 2;\n    add.u32 %r33, %r33, %r19;\n$L_KK:\n",
    );
    for i in 0..4u32 {
        let _ = writeln!(out, "    ld.shared.f32 %f{}, [%r32+{}];", 30 + i, 64 * i);
    }
    for j in 0..4u32 {
        let _ = writeln!(out, "    ld.shared.f32 %f{}, [%r33+{}];", 34 + j, 64 * j);
    }
    for i in 0..4u32 {
        for j in 0..4u32 {
            let acc = 10 + 4 * i + j;
            let _ = writeln!(
                out,
                "    fma.rn.f32 %f{acc}, %f{}, %f{}, %f{acc};",
                30 + i,
                34 + j
            );
        }
    }
    out.push_str(
        "    add.u32 %r32, %r32, 260;\n    add.u32 %r33, %r33, 260;\n    add.u32 %r31, %r31, 1;\n    \
         setp.lt.u32 %p6, %r31, 16;\n    @%p6 bra $L_KK;\n    bar.sync 0;\n    add.u32 %r20, %r20, 16;\n    \
         bra $L_KT;\n$L_EPI:\n",
    );
    for i in 0..4u32 {
        for j in 0..4u32 {
            let acc = 10 + 4 * i + j;
            let tag = format!("{i}_{j}");
            let _ = write!(
                out,
                "    add.u32 %r40, %r12, %r16;\n    add.u32 %r40, %r40, {ri};\n    add.u32 %r41, %r13, %r17;\n    \
                 add.u32 %r41, %r41, {cj};\n    setp.lt.u32 %p4, %r40, %r1;\n    @%p4 setp.lt.u32 %p4, %r41, %r2;\n    \
                 @!%p4 bra $L_SKIP_{tag};\n    mul.wide.u32 %rd30, %r41, %r6;\n    cvt.u64.u32 %rd31, %r40;\n    \
                 add.u64 %rd30, %rd30, %rd31;\n    add.u64 %rd30, %rd30, %rd17;\n    mul.f32 %f6, %f{acc}, %f1;\n",
                ri = 16 * i,
                cj = 16 * j
            );
            emit_store(out, mode, &tag, "%r40", "%r41");
            let _ = writeln!(out, "$L_SKIP_{tag}:");
        }
    }
    out.push_str("    ret;\n}\n\n");
}

fn emit_tiled_f32_splitk(out: &mut String, name: &str) {
    let _ = writeln!(
        out,
        ".visible .entry {name}(\n    \
         .param .u64 A_ptr,\n    .param .u64 B_ptr,\n    .param .u64 WS_ptr,\n    \
         .param .u32 m,\n    .param .u32 n,\n    .param .u32 k,\n    \
         .param .u32 lda,\n    .param .u32 ldb,\n    \
         .param .u32 trans_a,\n    .param .u32 trans_b,\n    .param .u32 split_k\n)\n{{"
    );
    let _ = writeln!(out, "    .shared .align 4 .b8 {name}_As[4160];");
    let _ = writeln!(out, "    .shared .align 4 .b8 {name}_Bs[4160];");
    out.push_str(REG_DECLS);
    out.push_str(
        "    ld.param.u64 %rd1, [A_ptr];\n    ld.param.u64 %rd2, [B_ptr];\n    \
         ld.param.u64 %rd3, [WS_ptr];\n    ld.param.u32 %r1, [m];\n    ld.param.u32 %r2, [n];\n    \
         ld.param.u32 %r3, [k];\n    ld.param.u32 %r4, [lda];\n    ld.param.u32 %r5, [ldb];\n    \
         ld.param.u32 %r10, [trans_a];\n    ld.param.u32 %r11, [trans_b];\n    \
         ld.param.u32 %r6, [split_k];\n    \
         cvta.to.global.u64 %rd4, %rd1;\n    cvta.to.global.u64 %rd5, %rd2;\n    \
         cvta.to.global.u64 %rd6, %rd3;\n    mov.u64 %rd15, 0;\n    mov.u64 %rd16, 0;\n    \
         mov.u32 %r14, %ctaid.z;\n    mov.u32 %r15, %tid.x;\n    \
         mov.u32 %r12, %ctaid.x;\n    shl.b32 %r12, %r12, 6;\n    \
         mov.u32 %r13, %ctaid.y;\n    shl.b32 %r13, %r13, 6;\n    \
         and.b32 %r16, %r15, 15;\n    shr.u32 %r17, %r15, 4;\n    \
         setp.ne.u32 %p2, %r10, 0;\n    setp.ne.u32 %p3, %r11, 0;\n    \
         add.u32 %r7, %r3, %r6;\n    sub.u32 %r7, %r7, 1;\n    div.u32 %r7, %r7, %r6;\n    \
         add.u32 %r7, %r7, 15;\n    and.b32 %r7, %r7, 4294967280;\n    \
         mul.lo.u32 %r20, %r14, %r7;\n    add.u32 %r8, %r20, %r7;\n    min.u32 %r8, %r8, %r3;\n",
    );
    let _ = writeln!(out, "    mov.u32 %r18, {name}_As;\n    mov.u32 %r19, {name}_Bs;");
    for acc in 10..26 {
        let _ = writeln!(out, "    mov.f32 %f{acc}, 0f00000000;");
    }
    out.push_str("$L_KT:\n    setp.ge.u32 %p1, %r20, %r8;\n    @%p1 bra $L_EPI;\n");

    for e in 0..4u32 {
        let _ = write!(
            out,
            "    add.u32 %r21, %r15, {off};\n    and.b32 %r22, %r21, 63;\n    shr.u32 %r23, %r21, 6;\n    \
             shr.u32 %r24, %r21, 4;\n    and.b32 %r25, %r21, 15;\n    selp.u32 %r26, %r24, %r22, %p2;\n    \
             selp.u32 %r27, %r25, %r23, %p2;\n    add.u32 %r28, %r12, %r26;\n    add.u32 %r29, %r20, %r27;\n    \
             setp.lt.u32 %p4, %r28, %r1;\n    @%p4 setp.lt.u32 %p4, %r29, %r8;\n    \
             mul.wide.u32 %rd20, %r29, %r4;\n    cvt.u64.u32 %rd21, %r28;\n    add.u64 %rd22, %rd20, %rd21;\n    \
             mul.wide.u32 %rd23, %r28, %r4;\n    cvt.u64.u32 %rd24, %r29;\n    add.u64 %rd25, %rd23, %rd24;\n    \
             selp.u64 %rd26, %rd25, %rd22, %p2;\n    add.u64 %rd26, %rd26, %rd15;\n    \
             shl.b64 %rd26, %rd26, 2;\n    add.u64 %rd27, %rd4, %rd26;\n    mov.f32 %f5, 0f00000000;\n",
            off = 256 * e
        );
        LtElem::F32.load(out, "@%p4 ", "%f5", "%rd27");
        out.push_str(
            "    mad.lo.u32 %r30, %r27, 65, %r26;\n    shl.b32 %r30, %r30, 2;\n    \
             add.u32 %r30, %r30, %r18;\n    st.shared.f32 [%r30], %f5;\n",
        );
    }
    for e in 0..4u32 {
        let _ = write!(
            out,
            "    add.u32 %r21, %r15, {off};\n    and.b32 %r22, %r21, 15;\n    shr.u32 %r23, %r21, 4;\n    \
             and.b32 %r24, %r21, 63;\n    shr.u32 %r25, %r21, 6;\n    selp.u32 %r26, %r24, %r23, %p3;\n    \
             selp.u32 %r27, %r25, %r22, %p3;\n    add.u32 %r28, %r13, %r26;\n    add.u32 %r29, %r20, %r27;\n    \
             setp.lt.u32 %p4, %r28, %r2;\n    @%p4 setp.lt.u32 %p4, %r29, %r8;\n    \
             mul.wide.u32 %rd20, %r28, %r5;\n    cvt.u64.u32 %rd21, %r29;\n    add.u64 %rd22, %rd20, %rd21;\n    \
             mul.wide.u32 %rd23, %r29, %r5;\n    cvt.u64.u32 %rd24, %r28;\n    add.u64 %rd25, %rd23, %rd24;\n    \
             selp.u64 %rd26, %rd25, %rd22, %p3;\n    add.u64 %rd26, %rd26, %rd16;\n    \
             shl.b64 %rd26, %rd26, 2;\n    add.u64 %rd27, %rd5, %rd26;\n    mov.f32 %f5, 0f00000000;\n",
            off = 256 * e
        );
        LtElem::F32.load(out, "@%p4 ", "%f5", "%rd27");
        out.push_str(
            "    mad.lo.u32 %r30, %r27, 65, %r26;\n    shl.b32 %r30, %r30, 2;\n    \
             add.u32 %r30, %r30, %r19;\n    st.shared.f32 [%r30], %f5;\n",
        );
    }
    out.push_str(
        "    bar.sync 0;\n    mov.u32 %r31, 0;\n    shl.b32 %r32, %r16, 2;\n    add.u32 %r32, %r32, %r18;\n    \
         shl.b32 %r33, %r17, 2;\n    add.u32 %r33, %r33, %r19;\n$L_KK:\n",
    );
    for i in 0..4u32 {
        let _ = writeln!(out, "    ld.shared.f32 %f{}, [%r32+{}];", 30 + i, 64 * i);
    }
    for j in 0..4u32 {
        let _ = writeln!(out, "    ld.shared.f32 %f{}, [%r33+{}];", 34 + j, 64 * j);
    }
    for i in 0..4u32 {
        for j in 0..4u32 {
            let acc = 10 + 4 * i + j;
            let _ = writeln!(
                out,
                "    fma.rn.f32 %f{acc}, %f{}, %f{}, %f{acc};",
                30 + i,
                34 + j
            );
        }
    }
    out.push_str(
        "    add.u32 %r32, %r32, 260;\n    add.u32 %r33, %r33, 260;\n    add.u32 %r31, %r31, 1;\n    \
         setp.lt.u32 %p6, %r31, 16;\n    @%p6 bra $L_KK;\n    bar.sync 0;\n    add.u32 %r20, %r20, 16;\n    \
         bra $L_KT;\n$L_EPI:\n    mul.wide.u32 %rd17, %r1, %r2;\n    cvt.u64.u32 %rd7, %r14;\n    \
         mul.lo.u64 %rd17, %rd7, %rd17;\n",
    );
    for i in 0..4u32 {
        for j in 0..4u32 {
            let acc = 10 + 4 * i + j;
            let tag = format!("sk_{i}_{j}");
            let _ = write!(
                out,
                "    add.u32 %r40, %r12, %r16;\n    add.u32 %r40, %r40, {ri};\n    \
                 add.u32 %r41, %r13, %r17;\n    add.u32 %r41, %r41, {cj};\n    \
                 setp.lt.u32 %p4, %r40, %r1;\n    @%p4 setp.lt.u32 %p4, %r41, %r2;\n    \
                 @!%p4 bra $L_SKIP_{tag};\n    \
                 mul.wide.u32 %rd30, %r41, %r1;\n    cvt.u64.u32 %rd31, %r40;\n    \
                 add.u64 %rd30, %rd30, %rd31;\n    add.u64 %rd30, %rd30, %rd17;\n    \
                 shl.b64 %rd32, %rd30, 2;\n    add.u64 %rd33, %rd6, %rd32;\n    \
                 st.global.f32 [%rd33], %f{acc};\n$L_SKIP_{tag}:\n",
                ri = 16 * i,
                cj = 16 * j
            );
        }
    }
    out.push_str("    ret;\n}\n\n");
}

fn emit_gemv_tn(out: &mut String, name: &str, elem: LtElem, mode: OutMode) {
    let es = elem.elem_shift();
    emit_header(out, name, mode);
    out.push_str("{\n");
    out.push_str(REG_DECLS);
    emit_prologue(out, mode);
    let _ = write!(
        out,
        "    shr.u32 %r16, %r15, 5;\n    and.b32 %r17, %r15, 31;\n    mov.u32 %r12, %ctaid.x;\n    \
         shl.b32 %r12, %r12, 3;\n    add.u32 %r18, %r12, %r16;\n    setp.ge.u32 %p1, %r18, %r1;\n    \
         @%p1 bra $L_EXIT;\n    mul.wide.u32 %rd20, %r18, %r4;\n    add.u64 %rd20, %rd20, %rd15;\n"
    );
    // Column predicates live in %p10.. only for non-Lt kernels (Lt uses %p10..%p15 for epilogue).
    debug_assert!(mode != OutMode::Lt);
    for j in 0..GEMV_MAX_N {
        let _ = write!(
            out,
            "    mov.f32 %f{acc}, 0f00000000;\n    setp.gt.u32 %p{p}, %r2, {j};\n    \
             mul.wide.u32 %rd{rd}, %r5, {j};\n    add.u64 %rd{rd}, %rd{rd}, %rd16;\n",
            acc = 10 + j,
            p = 10 + j,
            rd = 21 + j
        );
    }
    let _ = write!(
        out,
        "    mov.u32 %r20, %r17;\n$L_K:\n    setp.ge.u32 %p1, %r20, %r3;\n    @%p1 bra $L_RED;\n    \
         cvt.u64.u32 %rd30, %r20;\n    add.u64 %rd31, %rd20, %rd30;\n    shl.b64 %rd31, %rd31, {es};\n    \
         add.u64 %rd31, %rd4, %rd31;\n"
    );
    elem.load(out, "", "%f5", "%rd31");
    for j in 0..GEMV_MAX_N {
        let _ = write!(
            out,
            "    add.u64 %rd32, %rd{rd}, %rd30;\n    shl.b64 %rd32, %rd32, {es};\n    add.u64 %rd32, %rd5, %rd32;\n",
            rd = 21 + j
        );
        let guard = format!("@%p{} ", 10 + j);
        elem.load(out, &guard, "%f6", "%rd32");
        let _ = writeln!(
            out,
            "    {guard}fma.rn.f32 %f{acc}, %f5, %f6, %f{acc};",
            acc = 10 + j
        );
    }
    out.push_str("    add.u32 %r20, %r20, 32;\n    bra $L_K;\n$L_RED:\n");
    for j in 0..GEMV_MAX_N {
        for d in [16, 8, 4, 2, 1] {
            let _ = write!(
                out,
                "    shfl.sync.bfly.b32 %f7, %f{acc}, {d}, 31, 0xffffffff;\n    add.f32 %f{acc}, %f{acc}, %f7;\n",
                acc = 10 + j
            );
        }
    }
    out.push_str("    setp.ne.u32 %p1, %r17, 0;\n    @%p1 bra $L_EXIT;\n");
    for j in 0..GEMV_MAX_N {
        let tag = format!("c{j}");
        let _ = write!(
            out,
            "    @!%p{p} bra $L_EXIT;\n    mul.wide.u32 %rd30, %r6, {j};\n    cvt.u64.u32 %rd31, %r18;\n    \
             add.u64 %rd30, %rd30, %rd31;\n    add.u64 %rd30, %rd30, %rd17;\n    mul.f32 %f6, %f{acc}, %f1;\n",
            p = 10 + j,
            acc = 10 + j
        );
        emit_store(out, mode, &tag, "%r18", "%r18");
    }
    out.push_str("$L_EXIT:\n    ret;\n}\n\n");
}

/// Operand type pairs with a generated cuBLASLt kernel.
pub const LT_TYPE_PAIRS: [(LtElem, LtElem); 7] = [
    (LtElem::F32, LtElem::F32),
    (LtElem::F16, LtElem::F16),
    (LtElem::Bf16, LtElem::Bf16),
    (LtElem::E4m3, LtElem::E4m3),
    (LtElem::E4m3, LtElem::E5m2),
    (LtElem::E5m2, LtElem::E4m3),
    (LtElem::E5m2, LtElem::E5m2),
];

/// Kernel name of the cuBLASLt GEMM for operand types `(a, b)`.
pub fn lt_kernel_name(a: LtElem, b: LtElem) -> String {
    format!("amda_gemm_lt_{}_{}", a.suffix(), b.suffix())
}

/// Builds the full PTX module text for all fast GEMM / GEMV / cuBLASLt kernels.
pub fn build_fast_gemm_kernels_ptx() -> String {
    let mut out = String::with_capacity(512 * 1024);
    out.push_str(".version 7.8\n.target sm_80\n.address_size 64\n\n");
    for (name, elem, mode) in [
        (TILED_F32, LtElem::F32, OutMode::F32Only),
        (TILED_F16, LtElem::F16, OutMode::F16OrF32),
        (TILED_BF16, LtElem::Bf16, OutMode::Bf16OrF32),
    ] {
        emit_tiled(&mut out, name, elem, elem, mode);
    }
    emit_tiled_f32_splitk(&mut out, TILED_F32_SPLITK);
    for (name, elem, mode) in [
        (GEMV_TN_F32, LtElem::F32, OutMode::F32Only),
        (GEMV_TN_F16, LtElem::F16, OutMode::F16OrF32),
        (GEMV_TN_BF16, LtElem::Bf16, OutMode::Bf16OrF32),
    ] {
        emit_gemv_tn(&mut out, name, elem, mode);
    }
    for (a, b) in LT_TYPE_PAIRS {
        emit_tiled(&mut out, &lt_kernel_name(a, b), a, b, OutMode::Lt);
    }
    emit_flash_attn_ptx(&mut out);
    out
}

/// Emits portable warp-per-query online-softmax GQA FlashAttention (`head_dim <= 128`) sharing the
/// 12-argument 64-byte ABI of the CDNA MFMA / split-KV FlashAttention kernels.
fn emit_flash_attn_ptx(out: &mut String) {
    let _ = write!(
        out,
        ".visible .entry {FLASH_ATTN_PTX_F16}(\n    \
         .param .u64 Q_ptr,\n    .param .u64 K_ptr,\n    .param .u64 V_ptr,\n    .param .u64 O_ptr,\n    \
         .param .u32 num_heads_q,\n    .param .u32 num_heads_kv,\n    .param .u32 seq_q,\n    \
         .param .u32 seq_kv,\n    .param .u32 head_dim,\n    .param .f32 scale,\n    \
         .param .u32 causal,\n    .param .u32 q_offset\n)\n{{\n    \
         .reg .pred %p<10>;\n    .reg .b16 %h<4>;\n    .reg .f32 %f<28>;\n    \
         .reg .b32 %r<32>;\n    .reg .b64 %rd<24>;\n\n    \
         mov.u32 %r1, %ctaid.x;\n    mov.u32 %r2, %ctaid.y;\n    mov.u32 %r3, %ctaid.z;\n    \
         mov.u32 %r4, %tid.x;\n    ld.param.u32 %r5, [num_heads_q];\n    \
         ld.param.u32 %r6, [num_heads_kv];\n    ld.param.u32 %r7, [seq_q];\n    \
         ld.param.u32 %r8, [seq_kv];\n    ld.param.u32 %r9, [head_dim];\n    \
         ld.param.f32 %f1, [scale];\n    ld.param.u32 %r10, [causal];\n    \
         ld.param.u32 %r11, [q_offset];\n    \
         setp.ge.u32 %p6, %r1, %r7;\n    @%p6 bra $L_FA_EXIT;\n\n    \
         mul.lo.u32 %r12, %r2, %r6;\n    mov.u32 %r13, 0;\n    mov.u32 %r14, %r5;\n\
         $L_FA_HKV:\n    setp.gt.u32 %p6, %r14, %r12;\n    @%p6 bra $L_FA_HKV_DONE;\n    \
         add.u32 %r13, %r13, 1;\n    add.u32 %r14, %r14, %r5;\n    bra $L_FA_HKV;\n\
         $L_FA_HKV_DONE:\n    \
         ld.param.u64 %rd1, [Q_ptr];\n    ld.param.u64 %rd2, [K_ptr];\n    \
         ld.param.u64 %rd3, [V_ptr];\n    ld.param.u64 %rd4, [O_ptr];\n    \
         cvta.to.global.u64 %rd1, %rd1;\n    cvta.to.global.u64 %rd2, %rd2;\n    \
         cvta.to.global.u64 %rd3, %rd3;\n    cvta.to.global.u64 %rd4, %rd4;\n    \
         cvt.u64.u32 %rd5, %r3;\n    cvt.u64.u32 %rd6, %r5;\n    mul.lo.u64 %rd5, %rd5, %rd6;\n    \
         cvt.u64.u32 %rd6, %r2;\n    add.u64 %rd5, %rd5, %rd6;\n    cvt.u64.u32 %rd6, %r7;\n    \
         mul.lo.u64 %rd5, %rd5, %rd6;\n    cvt.u64.u32 %rd6, %r1;\n    add.u64 %rd5, %rd5, %rd6;\n    \
         cvt.u64.u32 %rd9, %r9;\n    mul.lo.u64 %rd5, %rd5, %rd9;\n    shl.b64 %rd5, %rd5, 1;\n    \
         add.u64 %rd10, %rd1, %rd5;\n    add.u64 %rd11, %rd4, %rd5;\n\n    \
         cvt.u64.u32 %rd5, %r3;\n    cvt.u64.u32 %rd6, %r6;\n    mul.lo.u64 %rd5, %rd5, %rd6;\n    \
         cvt.u64.u32 %rd6, %r13;\n    add.u64 %rd5, %rd5, %rd6;\n    cvt.u64.u32 %rd6, %r8;\n    \
         mul.lo.u64 %rd5, %rd5, %rd6;\n    mul.lo.u64 %rd5, %rd5, %rd9;\n    shl.b64 %rd5, %rd5, 1;\n    \
         add.u64 %rd12, %rd2, %rd5;\n    add.u64 %rd13, %rd3, %rd5;\n\n"
    );
    for c in 0..4u32 {
        let off = c * 32;
        let _ = write!(
            out,
            "    add.u32 %r{dr}, %r4, {off};\n    setp.lt.u32 %p{p}, %r{dr}, %r9;\n    \
             cvt.u64.u32 %rd{doff}, %r{dr};\n    shl.b64 %rd{doff}, %rd{doff}, 1;\n    \
             mov.f32 %f{qf}, 0f00000000;\n    add.u64 %rd20, %rd10, %rd{doff};\n    \
             @%p{p} ld.global.f16 %h0, [%rd20];\n    @%p{p} cvt.f32.f16 %f{qf}, %h0;\n    \
             mov.f32 %f{of}, 0f00000000;\n",
            dr = 20 + c,
            p = 1 + c,
            doff = 16 + c,
            qf = 10 + c,
            of = 20 + c,
        );
    }
    out.push_str(
        "    add.u32 %r14, %r1, %r11;\n    add.u32 %r14, %r14, 1;\n    \
         setp.lt.u32 %p6, %r14, %r8;\n    selp.u32 %r14, %r14, %r8, %p6;\n    \
         setp.ne.u32 %p6, %r10, 0;\n    selp.u32 %r14, %r14, %r8, %p6;\n    \
         mov.f32 %f14, 0fF1000000;\n    mov.f32 %f15, 0f00000000;\n    mov.u32 %r15, 0;\n\
         $L_FA_KV:\n    setp.ge.u32 %p6, %r15, %r14;\n    @%p6 bra $L_FA_DONE;\n    \
         cvt.u64.u32 %rd20, %r15;\n    mul.lo.u64 %rd20, %rd20, %rd9;\n    shl.b64 %rd20, %rd20, 1;\n    \
         add.u64 %rd14, %rd12, %rd20;\n    add.u64 %rd15, %rd13, %rd20;\n    \
         mov.f32 %f16, 0f00000000;\n",
    );
    for c in 0..4u32 {
        let _ = write!(
            out,
            "    mov.f32 %f17, 0f00000000;\n    add.u64 %rd20, %rd14, %rd{doff};\n    \
             @%p{p} ld.global.f16 %h0, [%rd20];\n    @%p{p} cvt.f32.f16 %f17, %h0;\n    \
             fma.rn.f32 %f16, %f{qf}, %f17, %f16;\n",
            doff = 16 + c,
            p = 1 + c,
            qf = 10 + c,
        );
    }
    for d in [16, 8, 4, 2, 1] {
        let _ = write!(
            out,
            "    shfl.sync.bfly.b32 %f17, %f16, {d}, 31, 0xffffffff;\n    add.f32 %f16, %f16, %f17;\n"
        );
    }
    out.push_str(
        "    mul.f32 %f16, %f16, %f1;\n    max.f32 %f17, %f14, %f16;\n    \
         sub.f32 %f18, %f14, %f17;\n    mul.f32 %f18, %f18, 0f3FB8AA3B;\n    \
         ex2.approx.f32 %f18, %f18;\n    sub.f32 %f19, %f16, %f17;\n    \
         mul.f32 %f19, %f19, 0f3FB8AA3B;\n    ex2.approx.f32 %f19, %f19;\n    \
         fma.rn.f32 %f15, %f15, %f18, %f19;\n    mov.f32 %f14, %f17;\n",
    );
    for c in 0..4u32 {
        let _ = write!(
            out,
            "    mul.f32 %f{of}, %f{of}, %f18;\n    mov.f32 %f17, 0f00000000;\n    \
             add.u64 %rd20, %rd15, %rd{doff};\n    @%p{p} ld.global.f16 %h0, [%rd20];\n    \
             @%p{p} cvt.f32.f16 %f17, %h0;\n    fma.rn.f32 %f{of}, %f19, %f17, %f{of};\n",
            of = 20 + c,
            doff = 16 + c,
            p = 1 + c,
        );
    }
    out.push_str(
        "    add.u32 %r15, %r15, 1;\n    bra $L_FA_KV;\n\
         $L_FA_DONE:\n    setp.gt.f32 %p6, %f15, 0f00000000;\n    \
         mov.f32 %f18, 0f00000000;\n    @%p6 rcp.approx.f32 %f18, %f15;\n",
    );
    for c in 0..4u32 {
        let _ = write!(
            out,
            "    mul.f32 %f17, %f{of}, %f18;\n    cvt.rn.f16.f32 %h0, %f17;\n    \
             add.u64 %rd20, %rd11, %rd{doff};\n    @%p{p} st.global.f16 [%rd20], %h0;\n",
            of = 20 + c,
            doff = 16 + c,
            p = 1 + c,
        );
    }
    out.push_str("$L_FA_EXIT:\n    ret;\n}\n\n");
}

static FAST_PTX: OnceLock<String> = OnceLock::new();

/// NUL-terminated PTX image suitable for `cuModuleLoadData`.
pub fn fast_gemm_kernels_ptx() -> &'static str {
    FAST_PTX.get_or_init(|| {
        let mut s = build_fast_gemm_kernels_ptx();
        s.push('\0');
        s
    })
}

/// PTX source without the trailing NUL, for Rust-side parsers.
pub fn fast_gemm_kernels_ptx_source() -> &'static str {
    fast_gemm_kernels_ptx().trim_end_matches('\0')
}

/// Host reference decoder for OCP `e4m3fn` bytes (used by tests and the CPU fallback).
pub fn decode_e4m3(byte: u8) -> f32 {
    if (byte & 0x7F) == 0x7F {
        return f32::NAN;
    }
    let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = i32::from((byte >> 3) & 0xF);
    let m = f32::from(byte & 0x7);
    if e == 0 {
        sign * m * (2.0f32).powi(-9)
    } else {
        sign * (1.0 + m / 8.0) * (2.0f32).powi(e - 7)
    }
}

/// Host reference decoder for `e5m2` bytes.
pub fn decode_e5m2(byte: u8) -> f32 {
    let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = i32::from((byte >> 2) & 0x1F);
    let m = f32::from(byte & 0x3);
    if e == 0 {
        sign * m * (2.0f32).powi(-16)
    } else if e == 31 {
        if m == 0.0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        sign * (1.0 + m / 4.0) * (2.0f32).powi(e - 15)
    }
}
