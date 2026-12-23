//! Embedded AMDA GPU PTX GEMM kernels powering `libamda_cublas`.

/// Unified multi-entry PTX module containing strided 64-bit GEMM kernels
/// (`amda_gemm_f32`, `amda_gemm_f16`, `amda_gemm_bf16`) and GPU-indirect batched GEMM kernels
/// (`amda_gemm_f32_batched_indirect`, `amda_gemm_f16_batched_indirect`, `amda_gemm_bf16_batched_indirect`).
pub const GEMM_KERNELS_PTX: &str = concat!(
    r#"
    .version 7.8
    .target sm_80
    .address_size 64

    .visible .entry amda_gemm_f32(
        .param .u64 A_ptr,
        .param .u64 B_ptr,
        .param .u64 C_ptr,
        .param .u32 m,
        .param .u32 n,
        .param .u32 k,
        .param .u32 lda,
        .param .u32 ldb,
        .param .u32 ldc,
        .param .u64 stride_a,
        .param .u64 stride_b,
        .param .u64 stride_c,
        .param .u32 trans_a,
        .param .u32 trans_b,
        .param .f32 alpha,
        .param .f32 beta
    )
    {
        .reg .pred %p<6>;
        .reg .f32 %f<8>;
        .reg .b32 %r<22>;
        .reg .b64 %rd<28>;

        ld.param.u64 %rd1, [A_ptr];
        ld.param.u64 %rd2, [B_ptr];
        ld.param.u64 %rd3, [C_ptr];
        ld.param.u32 %r1, [m];
        ld.param.u32 %r2, [n];
        ld.param.u32 %r3, [k];
        ld.param.u32 %r4, [lda];
        ld.param.u32 %r5, [ldb];
        ld.param.u32 %r6, [ldc];
        ld.param.u64 %rd12, [stride_a];
        ld.param.u64 %rd13, [stride_b];
        ld.param.u64 %rd14, [stride_c];
        ld.param.u32 %r10, [trans_a];
        ld.param.u32 %r11, [trans_b];
        ld.param.f32 %f1, [alpha];
        ld.param.f32 %f2, [beta];

        mov.u32 %r12, %ctaid.x;
        mov.u32 %r13, %tid.x;
        mad.lo.u32 %r14, %r12, 16, %r13;
        mov.u32 %r12, %ctaid.y;
        mov.u32 %r13, %tid.y;
        mad.lo.u32 %r15, %r12, 16, %r13;
        mov.u32 %r16, %ctaid.z;

        setp.ge.u32 %p1, %r14, %r1;
        @%p1 bra $L_EXIT;
        setp.ge.u32 %p1, %r15, %r2;
        @%p1 bra $L_EXIT;

        cvt.u64.u32 %rd15, %r16;
        mul.lo.u64 %rd16, %rd15, %rd12;
        mul.lo.u64 %rd17, %rd15, %rd13;
        mul.lo.u64 %rd18, %rd15, %rd14;

        cvt.u64.u32 %rd19, %r14;
        cvt.u64.u32 %rd20, %r15;
        mul.wide.u32 %rd21, %r14, %r4;
        mul.wide.u32 %rd22, %r15, %r5;

        cvta.to.global.u64 %rd4, %rd1;
        cvta.to.global.u64 %rd5, %rd2;
        cvta.to.global.u64 %rd6, %rd3;

        setp.ne.u32 %p2, %r10, 0;
        setp.ne.u32 %p3, %r11, 0;

        mov.f32 %f3, 0f00000000;
        mov.u32 %r20, 0;

    $L_LOOP:
        setp.ge.u32 %p4, %r20, %r3;
        @%p4 bra $L_AFTER_LOOP;

        cvt.u64.u32 %rd23, %r20;
        mul.wide.u32 %rd24, %r20, %r4;
        add.u64 %rd24, %rd24, %rd19;
        add.u64 %rd25, %rd21, %rd23;
        selp.u64 %rd26, %rd25, %rd24, %p2;
        add.u64 %rd26, %rd26, %rd16;
        mul.lo.u64 %rd7, %rd26, 4;
        add.u64 %rd8, %rd4, %rd7;
        ld.global.f32 %f4, [%rd8];

        add.u64 %rd24, %rd22, %rd23;
        mul.wide.u32 %rd25, %r20, %r5;
        add.u64 %rd25, %rd25, %rd20;
        selp.u64 %rd27, %rd25, %rd24, %p3;
        add.u64 %rd27, %rd27, %rd17;
        mul.lo.u64 %rd9, %rd27, 4;
        add.u64 %rd10, %rd5, %rd9;
        ld.global.f32 %f5, [%rd10];

        fma.rn.f32 %f3, %f4, %f5, %f3;
        add.u32 %r20, %r20, 1;
        bra $L_LOOP;

    $L_AFTER_LOOP:
        mul.f32 %f6, %f3, %f1;
        mul.wide.u32 %rd24, %r15, %r6;
        add.u64 %rd24, %rd24, %rd19;
        add.u64 %rd24, %rd24, %rd18;
        mul.lo.u64 %rd7, %rd24, 4;
        add.u64 %rd11, %rd6, %rd7;

        setp.eq.f32 %p5, %f2, 0f00000000;
        @%p5 bra $L_STORE;
        ld.global.f32 %f7, [%rd11];
        fma.rn.f32 %f6, %f2, %f7, %f6;

    $L_STORE:
        st.global.f32 [%rd11], %f6;

    $L_EXIT:
        ret;
    }

    .visible .entry amda_gemm_f16(
        .param .u64 A_ptr,
        .param .u64 B_ptr,
        .param .u64 C_ptr,
        .param .u32 m,
        .param .u32 n,
        .param .u32 k,
        .param .u32 lda,
        .param .u32 ldb,
        .param .u32 ldc,
        .param .u64 stride_a,
        .param .u64 stride_b,
        .param .u64 stride_c,
        .param .u32 trans_a,
        .param .u32 trans_b,
        .param .f32 alpha,
        .param .f32 beta,
        .param .u32 out_is_f32
    )
    {
        .reg .pred %p<7>;
        .reg .b16 %h<4>;
        .reg .f32 %f<8>;
        .reg .b32 %r<23>;
        .reg .b64 %rd<28>;

        ld.param.u64 %rd1, [A_ptr];
        ld.param.u64 %rd2, [B_ptr];
        ld.param.u64 %rd3, [C_ptr];
        ld.param.u32 %r1, [m];
        ld.param.u32 %r2, [n];
        ld.param.u32 %r3, [k];
        ld.param.u32 %r4, [lda];
        ld.param.u32 %r5, [ldb];
        ld.param.u32 %r6, [ldc];
        ld.param.u64 %rd12, [stride_a];
        ld.param.u64 %rd13, [stride_b];
        ld.param.u64 %rd14, [stride_c];
        ld.param.u32 %r10, [trans_a];
        ld.param.u32 %r11, [trans_b];
        ld.param.f32 %f1, [alpha];
        ld.param.f32 %f2, [beta];
        ld.param.u32 %r22, [out_is_f32];

        mov.u32 %r12, %ctaid.x;
        mov.u32 %r13, %tid.x;
        mad.lo.u32 %r14, %r12, 16, %r13;
        mov.u32 %r12, %ctaid.y;
        mov.u32 %r13, %tid.y;
        mad.lo.u32 %r15, %r12, 16, %r13;
        mov.u32 %r16, %ctaid.z;

        setp.ge.u32 %p1, %r14, %r1;
        @%p1 bra $L_EXIT;
        setp.ge.u32 %p1, %r15, %r2;
        @%p1 bra $L_EXIT;

        cvt.u64.u32 %rd15, %r16;
        mul.lo.u64 %rd16, %rd15, %rd12;
        mul.lo.u64 %rd17, %rd15, %rd13;
        mul.lo.u64 %rd18, %rd15, %rd14;

        cvt.u64.u32 %rd19, %r14;
        cvt.u64.u32 %rd20, %r15;
        mul.wide.u32 %rd21, %r14, %r4;
        mul.wide.u32 %rd22, %r15, %r5;

        cvta.to.global.u64 %rd4, %rd1;
        cvta.to.global.u64 %rd5, %rd2;
        cvta.to.global.u64 %rd6, %rd3;

        setp.ne.u32 %p2, %r10, 0;
        setp.ne.u32 %p3, %r11, 0;
        setp.ne.u32 %p6, %r22, 0;

        mov.f32 %f3, 0f00000000;
        mov.u32 %r20, 0;

    $L_LOOP:
        setp.ge.u32 %p4, %r20, %r3;
        @%p4 bra $L_AFTER_LOOP;

        cvt.u64.u32 %rd23, %r20;
        mul.wide.u32 %rd24, %r20, %r4;
        add.u64 %rd24, %rd24, %rd19;
        add.u64 %rd25, %rd21, %rd23;
        selp.u64 %rd26, %rd25, %rd24, %p2;
        add.u64 %rd26, %rd26, %rd16;
        mul.lo.u64 %rd7, %rd26, 2;
        add.u64 %rd8, %rd4, %rd7;
        ld.global.f16 %h0, [%rd8];
        cvt.f32.f16 %f4, %h0;

        add.u64 %rd24, %rd22, %rd23;
        mul.wide.u32 %rd25, %r20, %r5;
        add.u64 %rd25, %rd25, %rd20;
        selp.u64 %rd27, %rd25, %rd24, %p3;
        add.u64 %rd27, %rd27, %rd17;
        mul.lo.u64 %rd9, %rd27, 2;
        add.u64 %rd10, %rd5, %rd9;
        ld.global.f16 %h1, [%rd10];
        cvt.f32.f16 %f5, %h1;

        fma.rn.f32 %f3, %f4, %f5, %f3;
        add.u32 %r20, %r20, 1;
        bra $L_LOOP;

    $L_AFTER_LOOP:
        mul.f32 %f6, %f3, %f1;
        mul.wide.u32 %rd24, %r15, %r6;
        add.u64 %rd24, %rd24, %rd19;
        add.u64 %rd24, %rd24, %rd18;
        @%p6 bra $L_OUT_F32;

        mul.lo.u64 %rd7, %rd24, 2;
        add.u64 %rd11, %rd6, %rd7;
        setp.eq.f32 %p5, %f2, 0f00000000;
        @%p5 bra $L_STORE_F16;
        ld.global.f16 %h2, [%rd11];
        cvt.f32.f16 %f7, %h2;
        fma.rn.f32 %f6, %f2, %f7, %f6;

    $L_STORE_F16:
        cvt.rn.f16.f32 %h3, %f6;
        st.global.f16 [%rd11], %h3;
        bra $L_EXIT;

    $L_OUT_F32:
        mul.lo.u64 %rd7, %rd24, 4;
        add.u64 %rd11, %rd6, %rd7;
        setp.eq.f32 %p5, %f2, 0f00000000;
        @%p5 bra $L_STORE_F32;
        ld.global.f32 %f7, [%rd11];
        fma.rn.f32 %f6, %f2, %f7, %f6;

    $L_STORE_F32:
        st.global.f32 [%rd11], %f6;

    $L_EXIT:
        ret;
    }

    .visible .entry amda_gemm_bf16(
        .param .u64 A_ptr,
        .param .u64 B_ptr,
        .param .u64 C_ptr,
        .param .u32 m,
        .param .u32 n,
        .param .u32 k,
        .param .u32 lda,
        .param .u32 ldb,
        .param .u32 ldc,
        .param .u64 stride_a,
        .param .u64 stride_b,
        .param .u64 stride_c,
        .param .u32 trans_a,
        .param .u32 trans_b,
        .param .f32 alpha,
        .param .f32 beta,
        .param .u32 out_is_f32
    )
    {
        .reg .pred %p<7>;
        .reg .b16 %h<4>;
        .reg .f32 %f<8>;
        .reg .b32 %r<23>;
        .reg .b64 %rd<28>;

        ld.param.u64 %rd1, [A_ptr];
        ld.param.u64 %rd2, [B_ptr];
        ld.param.u64 %rd3, [C_ptr];
        ld.param.u32 %r1, [m];
        ld.param.u32 %r2, [n];
        ld.param.u32 %r3, [k];
        ld.param.u32 %r4, [lda];
        ld.param.u32 %r5, [ldb];
        ld.param.u32 %r6, [ldc];
        ld.param.u64 %rd12, [stride_a];
        ld.param.u64 %rd13, [stride_b];
        ld.param.u64 %rd14, [stride_c];
        ld.param.u32 %r10, [trans_a];
        ld.param.u32 %r11, [trans_b];
        ld.param.f32 %f1, [alpha];
        ld.param.f32 %f2, [beta];
        ld.param.u32 %r22, [out_is_f32];

        mov.u32 %r12, %ctaid.x;
        mov.u32 %r13, %tid.x;
        mad.lo.u32 %r14, %r12, 16, %r13;
        mov.u32 %r12, %ctaid.y;
        mov.u32 %r13, %tid.y;
        mad.lo.u32 %r15, %r12, 16, %r13;
        mov.u32 %r16, %ctaid.z;

        setp.ge.u32 %p1, %r14, %r1;
        @%p1 bra $L_EXIT;
        setp.ge.u32 %p1, %r15, %r2;
        @%p1 bra $L_EXIT;

        cvt.u64.u32 %rd15, %r16;
        mul.lo.u64 %rd16, %rd15, %rd12;
        mul.lo.u64 %rd17, %rd15, %rd13;
        mul.lo.u64 %rd18, %rd15, %rd14;

        cvt.u64.u32 %rd19, %r14;
        cvt.u64.u32 %rd20, %r15;
        mul.wide.u32 %rd21, %r14, %r4;
        mul.wide.u32 %rd22, %r15, %r5;

        cvta.to.global.u64 %rd4, %rd1;
        cvta.to.global.u64 %rd5, %rd2;
        cvta.to.global.u64 %rd6, %rd3;

        setp.ne.u32 %p2, %r10, 0;
        setp.ne.u32 %p3, %r11, 0;
        setp.ne.u32 %p6, %r22, 0;

        mov.f32 %f3, 0f00000000;
        mov.u32 %r20, 0;

    $L_LOOP:
        setp.ge.u32 %p4, %r20, %r3;
        @%p4 bra $L_AFTER_LOOP;

        cvt.u64.u32 %rd23, %r20;
        mul.wide.u32 %rd24, %r20, %r4;
        add.u64 %rd24, %rd24, %rd19;
        add.u64 %rd25, %rd21, %rd23;
        selp.u64 %rd26, %rd25, %rd24, %p2;
        add.u64 %rd26, %rd26, %rd16;
        mul.lo.u64 %rd7, %rd26, 2;
        add.u64 %rd8, %rd4, %rd7;
        ld.global.bf16 %h0, [%rd8];
        cvt.f32.bf16 %f4, %h0;

        add.u64 %rd24, %rd22, %rd23;
        mul.wide.u32 %rd25, %r20, %r5;
        add.u64 %rd25, %rd25, %rd20;
        selp.u64 %rd27, %rd25, %rd24, %p3;
        add.u64 %rd27, %rd27, %rd17;
        mul.lo.u64 %rd9, %rd27, 2;
        add.u64 %rd10, %rd5, %rd9;
        ld.global.bf16 %h1, [%rd10];
        cvt.f32.bf16 %f5, %h1;

        fma.rn.f32 %f3, %f4, %f5, %f3;
        add.u32 %r20, %r20, 1;
        bra $L_LOOP;

    $L_AFTER_LOOP:
        mul.f32 %f6, %f3, %f1;
        mul.wide.u32 %rd24, %r15, %r6;
        add.u64 %rd24, %rd24, %rd19;
        add.u64 %rd24, %rd24, %rd18;
        @%p6 bra $L_OUT_F32;

        mul.lo.u64 %rd7, %rd24, 2;
        add.u64 %rd11, %rd6, %rd7;
        setp.eq.f32 %p5, %f2, 0f00000000;
        @%p5 bra $L_STORE_BF16;
        ld.global.bf16 %h2, [%rd11];
        cvt.f32.bf16 %f7, %h2;
        fma.rn.f32 %f6, %f2, %f7, %f6;

    $L_STORE_BF16:
        cvt.rn.bf16.f32 %h3, %f6;
        st.global.bf16 [%rd11], %h3;
        bra $L_EXIT;

    $L_OUT_F32:
        mul.lo.u64 %rd7, %rd24, 4;
        add.u64 %rd11, %rd6, %rd7;
        setp.eq.f32 %p5, %f2, 0f00000000;
        @%p5 bra $L_STORE_F32;
        ld.global.f32 %f7, [%rd11];
        fma.rn.f32 %f6, %f2, %f7, %f6;

    $L_STORE_F32:
        st.global.f32 [%rd11], %f6;

    $L_EXIT:
        ret;
    }

    .visible .entry amda_gemm_f32_batched_indirect(
        .param .u64 A_array,
        .param .u64 B_array,
        .param .u64 C_array,
        .param .u32 m,
        .param .u32 n,
        .param .u32 k,
        .param .u32 lda,
        .param .u32 ldb,
        .param .u32 ldc,
        .param .u32 trans_a,
        .param .u32 trans_b,
        .param .f32 alpha,
        .param .f32 beta
    )
    {
        .reg .pred %p<6>;
        .reg .f32 %f<8>;
        .reg .b32 %r<22>;
        .reg .b64 %rd<26>;

        ld.param.u64 %rd1, [A_array];
        ld.param.u64 %rd2, [B_array];
        ld.param.u64 %rd3, [C_array];
        ld.param.u32 %r1, [m];
        ld.param.u32 %r2, [n];
        ld.param.u32 %r3, [k];
        ld.param.u32 %r4, [lda];
        ld.param.u32 %r5, [ldb];
        ld.param.u32 %r6, [ldc];
        ld.param.u32 %r10, [trans_a];
        ld.param.u32 %r11, [trans_b];
        ld.param.f32 %f1, [alpha];
        ld.param.f32 %f2, [beta];

        mov.u32 %r12, %ctaid.x;
        mov.u32 %r13, %tid.x;
        mad.lo.u32 %r14, %r12, 16, %r13;
        mov.u32 %r12, %ctaid.y;
        mov.u32 %r13, %tid.y;
        mad.lo.u32 %r15, %r12, 16, %r13;
        mov.u32 %r16, %ctaid.z;

        setp.ge.u32 %p1, %r14, %r1;
        @%p1 bra $L_EXIT;
        setp.ge.u32 %p1, %r15, %r2;
        @%p1 bra $L_EXIT;

        cvt.u64.u32 %rd18, %r14;
        cvt.u64.u32 %rd19, %r15;
        mul.wide.u32 %rd12, %r16, 8;

        cvta.to.global.u64 %rd13, %rd3;
        add.u64 %rd13, %rd13, %rd12;
        ld.global.u64 %rd14, [%rd13];
        cvta.to.global.u64 %rd6, %rd14;

        mov.f32 %f3, 0f00000000;
        setp.eq.u32 %p4, %r3, 0;
        @%p4 bra $L_AFTER_LOOP;

        cvta.to.global.u64 %rd15, %rd1;
        add.u64 %rd15, %rd15, %rd12;
        ld.global.u64 %rd16, [%rd15];
        cvta.to.global.u64 %rd4, %rd16;

        cvta.to.global.u64 %rd15, %rd2;
        add.u64 %rd15, %rd15, %rd12;
        ld.global.u64 %rd17, [%rd15];
        cvta.to.global.u64 %rd5, %rd17;

        mul.wide.u32 %rd20, %r14, %r4;
        mul.wide.u32 %rd21, %r15, %r5;

        setp.ne.u32 %p2, %r10, 0;
        setp.ne.u32 %p3, %r11, 0;
        mov.u32 %r20, 0;

    $L_LOOP:
        setp.ge.u32 %p4, %r20, %r3;
        @%p4 bra $L_AFTER_LOOP;

        cvt.u64.u32 %rd22, %r20;
        mul.wide.u32 %rd23, %r20, %r4;
        add.u64 %rd23, %rd23, %rd18;
        add.u64 %rd24, %rd20, %rd22;
        selp.u64 %rd25, %rd24, %rd23, %p2;
        mul.lo.u64 %rd7, %rd25, 4;
        add.u64 %rd8, %rd4, %rd7;
        ld.global.f32 %f4, [%rd8];

        add.u64 %rd23, %rd21, %rd22;
        mul.wide.u32 %rd24, %r20, %r5;
        add.u64 %rd24, %rd24, %rd19;
        selp.u64 %rd25, %rd24, %rd23, %p3;
        mul.lo.u64 %rd9, %rd25, 4;
        add.u64 %rd10, %rd5, %rd9;
        ld.global.f32 %f5, [%rd10];

        fma.rn.f32 %f3, %f4, %f5, %f3;
        add.u32 %r20, %r20, 1;
        bra $L_LOOP;

    $L_AFTER_LOOP:
        mul.f32 %f6, %f3, %f1;
        mul.wide.u32 %rd23, %r15, %r6;
        add.u64 %rd23, %rd23, %rd18;
        mul.lo.u64 %rd7, %rd23, 4;
        add.u64 %rd11, %rd6, %rd7;

        setp.eq.f32 %p5, %f2, 0f00000000;
        @%p5 bra $L_STORE;
        ld.global.f32 %f7, [%rd11];
        fma.rn.f32 %f6, %f2, %f7, %f6;

    $L_STORE:
        st.global.f32 [%rd11], %f6;

    $L_EXIT:
        ret;
    }

    .visible .entry amda_gemm_f16_batched_indirect(
        .param .u64 A_array,
        .param .u64 B_array,
        .param .u64 C_array,
        .param .u32 m,
        .param .u32 n,
        .param .u32 k,
        .param .u32 lda,
        .param .u32 ldb,
        .param .u32 ldc,
        .param .u32 trans_a,
        .param .u32 trans_b,
        .param .f32 alpha,
        .param .f32 beta,
        .param .u32 out_is_f32
    )
    {
        .reg .pred %p<7>;
        .reg .b16 %h<4>;
        .reg .f32 %f<8>;
        .reg .b32 %r<23>;
        .reg .b64 %rd<26>;

        ld.param.u64 %rd1, [A_array];
        ld.param.u64 %rd2, [B_array];
        ld.param.u64 %rd3, [C_array];
        ld.param.u32 %r1, [m];
        ld.param.u32 %r2, [n];
        ld.param.u32 %r3, [k];
        ld.param.u32 %r4, [lda];
        ld.param.u32 %r5, [ldb];
        ld.param.u32 %r6, [ldc];
        ld.param.u32 %r10, [trans_a];
        ld.param.u32 %r11, [trans_b];
        ld.param.f32 %f1, [alpha];
        ld.param.f32 %f2, [beta];
        ld.param.u32 %r22, [out_is_f32];

        mov.u32 %r12, %ctaid.x;
        mov.u32 %r13, %tid.x;
        mad.lo.u32 %r14, %r12, 16, %r13;
        mov.u32 %r12, %ctaid.y;
        mov.u32 %r13, %tid.y;
        mad.lo.u32 %r15, %r12, 16, %r13;
        mov.u32 %r16, %ctaid.z;

        setp.ge.u32 %p1, %r14, %r1;
        @%p1 bra $L_EXIT;
        setp.ge.u32 %p1, %r15, %r2;
        @%p1 bra $L_EXIT;

        cvt.u64.u32 %rd18, %r14;
        cvt.u64.u32 %rd19, %r15;
        setp.ne.u32 %p6, %r22, 0;
        mul.wide.u32 %rd12, %r16, 8;

        cvta.to.global.u64 %rd13, %rd3;
        add.u64 %rd13, %rd13, %rd12;
        ld.global.u64 %rd14, [%rd13];
        cvta.to.global.u64 %rd6, %rd14;

        mov.f32 %f3, 0f00000000;
        setp.eq.u32 %p4, %r3, 0;
        @%p4 bra $L_AFTER_LOOP;

        cvta.to.global.u64 %rd15, %rd1;
        add.u64 %rd15, %rd15, %rd12;
        ld.global.u64 %rd16, [%rd15];
        cvta.to.global.u64 %rd4, %rd16;

        cvta.to.global.u64 %rd15, %rd2;
        add.u64 %rd15, %rd15, %rd12;
        ld.global.u64 %rd17, [%rd15];
        cvta.to.global.u64 %rd5, %rd17;

        mul.wide.u32 %rd20, %r14, %r4;
        mul.wide.u32 %rd21, %r15, %r5;

        setp.ne.u32 %p2, %r10, 0;
        setp.ne.u32 %p3, %r11, 0;
        mov.u32 %r20, 0;

    $L_LOOP:
        setp.ge.u32 %p4, %r20, %r3;
        @%p4 bra $L_AFTER_LOOP;

        cvt.u64.u32 %rd22, %r20;
        mul.wide.u32 %rd23, %r20, %r4;
        add.u64 %rd23, %rd23, %rd18;
        add.u64 %rd24, %rd20, %rd22;
        selp.u64 %rd25, %rd24, %rd23, %p2;
        mul.lo.u64 %rd7, %rd25, 2;
        add.u64 %rd8, %rd4, %rd7;
        ld.global.f16 %h0, [%rd8];
        cvt.f32.f16 %f4, %h0;

        add.u64 %rd23, %rd21, %rd22;
        mul.wide.u32 %rd24, %r20, %r5;
        add.u64 %rd24, %rd24, %rd19;
        selp.u64 %rd25, %rd24, %rd23, %p3;
        mul.lo.u64 %rd9, %rd25, 2;
        add.u64 %rd10, %rd5, %rd9;
        ld.global.f16 %h1, [%rd10];
        cvt.f32.f16 %f5, %h1;

        fma.rn.f32 %f3, %f4, %f5, %f3;
        add.u32 %r20, %r20, 1;
        bra $L_LOOP;

    $L_AFTER_LOOP:
        mul.f32 %f6, %f3, %f1;
        mul.wide.u32 %rd23, %r15, %r6;
        add.u64 %rd23, %rd23, %rd18;
        @%p6 bra $L_OUT_F32;

        mul.lo.u64 %rd7, %rd23, 2;
        add.u64 %rd11, %rd6, %rd7;
        setp.eq.f32 %p5, %f2, 0f00000000;
        @%p5 bra $L_STORE_F16;
        ld.global.f16 %h2, [%rd11];
        cvt.f32.f16 %f7, %h2;
        fma.rn.f32 %f6, %f2, %f7, %f6;

    $L_STORE_F16:
        cvt.rn.f16.f32 %h3, %f6;
        st.global.f16 [%rd11], %h3;
        bra $L_EXIT;

    $L_OUT_F32:
        mul.lo.u64 %rd7, %rd23, 4;
        add.u64 %rd11, %rd6, %rd7;
        setp.eq.f32 %p5, %f2, 0f00000000;
        @%p5 bra $L_STORE_F32;
        ld.global.f32 %f7, [%rd11];
        fma.rn.f32 %f6, %f2, %f7, %f6;

    $L_STORE_F32:
        st.global.f32 [%rd11], %f6;

    $L_EXIT:
        ret;
    }

    .visible .entry amda_gemm_bf16_batched_indirect(
        .param .u64 A_array,
        .param .u64 B_array,
        .param .u64 C_array,
        .param .u32 m,
        .param .u32 n,
        .param .u32 k,
        .param .u32 lda,
        .param .u32 ldb,
        .param .u32 ldc,
        .param .u32 trans_a,
        .param .u32 trans_b,
        .param .f32 alpha,
        .param .f32 beta,
        .param .u32 out_is_f32
    )
    {
        .reg .pred %p<7>;
        .reg .b16 %h<4>;
        .reg .f32 %f<8>;
        .reg .b32 %r<23>;
        .reg .b64 %rd<26>;

        ld.param.u64 %rd1, [A_array];
        ld.param.u64 %rd2, [B_array];
        ld.param.u64 %rd3, [C_array];
        ld.param.u32 %r1, [m];
        ld.param.u32 %r2, [n];
        ld.param.u32 %r3, [k];
        ld.param.u32 %r4, [lda];
        ld.param.u32 %r5, [ldb];
        ld.param.u32 %r6, [ldc];
        ld.param.u32 %r10, [trans_a];
        ld.param.u32 %r11, [trans_b];
        ld.param.f32 %f1, [alpha];
        ld.param.f32 %f2, [beta];
        ld.param.u32 %r22, [out_is_f32];

        mov.u32 %r12, %ctaid.x;
        mov.u32 %r13, %tid.x;
        mad.lo.u32 %r14, %r12, 16, %r13;
        mov.u32 %r12, %ctaid.y;
        mov.u32 %r13, %tid.y;
        mad.lo.u32 %r15, %r12, 16, %r13;
        mov.u32 %r16, %ctaid.z;

        setp.ge.u32 %p1, %r14, %r1;
        @%p1 bra $L_EXIT;
        setp.ge.u32 %p1, %r15, %r2;
        @%p1 bra $L_EXIT;

        cvt.u64.u32 %rd18, %r14;
        cvt.u64.u32 %rd19, %r15;
        setp.ne.u32 %p6, %r22, 0;
        mul.wide.u32 %rd12, %r16, 8;

        cvta.to.global.u64 %rd13, %rd3;
        add.u64 %rd13, %rd13, %rd12;
        ld.global.u64 %rd14, [%rd13];
        cvta.to.global.u64 %rd6, %rd14;

        mov.f32 %f3, 0f00000000;
        setp.eq.u32 %p4, %r3, 0;
        @%p4 bra $L_AFTER_LOOP;

        cvta.to.global.u64 %rd15, %rd1;
        add.u64 %rd15, %rd15, %rd12;
        ld.global.u64 %rd16, [%rd15];
        cvta.to.global.u64 %rd4, %rd16;

        cvta.to.global.u64 %rd15, %rd2;
        add.u64 %rd15, %rd15, %rd12;
        ld.global.u64 %rd17, [%rd15];
        cvta.to.global.u64 %rd5, %rd17;

        mul.wide.u32 %rd20, %r14, %r4;
        mul.wide.u32 %rd21, %r15, %r5;

        setp.ne.u32 %p2, %r10, 0;
        setp.ne.u32 %p3, %r11, 0;
        mov.u32 %r20, 0;

    $L_LOOP:
        setp.ge.u32 %p4, %r20, %r3;
        @%p4 bra $L_AFTER_LOOP;

        cvt.u64.u32 %rd22, %r20;
        mul.wide.u32 %rd23, %r20, %r4;
        add.u64 %rd23, %rd23, %rd18;
        add.u64 %rd24, %rd20, %rd22;
        selp.u64 %rd25, %rd24, %rd23, %p2;
        mul.lo.u64 %rd7, %rd25, 2;
        add.u64 %rd8, %rd4, %rd7;
        ld.global.bf16 %h0, [%rd8];
        cvt.f32.bf16 %f4, %h0;

        add.u64 %rd23, %rd21, %rd22;
        mul.wide.u32 %rd24, %r20, %r5;
        add.u64 %rd24, %rd24, %rd19;
        selp.u64 %rd25, %rd24, %rd23, %p3;
        mul.lo.u64 %rd9, %rd25, 2;
        add.u64 %rd10, %rd5, %rd9;
        ld.global.bf16 %h1, [%rd10];
        cvt.f32.bf16 %f5, %h1;

        fma.rn.f32 %f3, %f4, %f5, %f3;
        add.u32 %r20, %r20, 1;
        bra $L_LOOP;

    $L_AFTER_LOOP:
        mul.f32 %f6, %f3, %f1;
        mul.wide.u32 %rd23, %r15, %r6;
        add.u64 %rd23, %rd23, %rd18;
        @%p6 bra $L_OUT_F32;

        mul.lo.u64 %rd7, %rd23, 2;
        add.u64 %rd11, %rd6, %rd7;
        setp.eq.f32 %p5, %f2, 0f00000000;
        @%p5 bra $L_STORE_BF16;
        ld.global.bf16 %h2, [%rd11];
        cvt.f32.bf16 %f7, %h2;
        fma.rn.f32 %f6, %f2, %f7, %f6;

    $L_STORE_BF16:
        cvt.rn.bf16.f32 %h3, %f6;
        st.global.bf16 [%rd11], %h3;
        bra $L_EXIT;

    $L_OUT_F32:
        mul.lo.u64 %rd7, %rd23, 4;
        add.u64 %rd11, %rd6, %rd7;
        setp.eq.f32 %p5, %f2, 0f00000000;
        @%p5 bra $L_STORE_F32;
        ld.global.f32 %f7, [%rd11];
        fma.rn.f32 %f6, %f2, %f7, %f6;

    $L_STORE_F32:
        st.global.f32 [%rd11], %f6;

    $L_EXIT:
        ret;
    }

    .visible .entry amda_sgemv_strided(
        .param .u64 A_ptr,
        .param .u64 x_ptr,
        .param .u64 y_ptr,
        .param .u32 out_len,
        .param .u32 in_len,
        .param .u32 lda,
        .param .u32 trans_a,
        .param .u64 start_x_bytes,
        .param .u64 step_x_bytes,
        .param .u64 start_y_bytes,
        .param .u64 step_y_bytes,
        .param .f32 alpha,
        .param .f32 beta
    )
    {
        .reg .pred %p<5>;
        .reg .f32 %f<8>;
        .reg .b32 %r<16>;
        .reg .b64 %rd<26>;

        ld.param.u64 %rd1, [A_ptr];
        ld.param.u64 %rd2, [x_ptr];
        ld.param.u64 %rd3, [y_ptr];
        ld.param.u32 %r1, [out_len];
        ld.param.u32 %r2, [in_len];
        ld.param.u32 %r3, [lda];
        ld.param.u32 %r4, [trans_a];
        ld.param.u64 %rd10, [start_x_bytes];
        ld.param.u64 %rd11, [step_x_bytes];
        ld.param.u64 %rd12, [start_y_bytes];
        ld.param.u64 %rd13, [step_y_bytes];
        ld.param.f32 %f1, [alpha];
        ld.param.f32 %f2, [beta];

        mov.u32 %r10, %ctaid.x;
        mov.u32 %r11, %ntid.x;
        mov.u32 %r12, %tid.x;
        mad.lo.u32 %r13, %r10, %r11, %r12;

        setp.ge.u32 %p1, %r13, %r1;
        @%p1 bra $L_EXIT;

        cvt.u64.u32 %rd14, %r13;
        cvta.to.global.u64 %rd6, %rd3;
        add.u64 %rd6, %rd6, %rd12;
        mul.lo.u64 %rd15, %rd14, %rd13;
        add.u64 %rd16, %rd6, %rd15;

        mov.f32 %f3, 0f00000000;
        setp.eq.u32 %p3, %r2, 0;
        @%p3 bra $L_AFTER_LOOP;

        cvta.to.global.u64 %rd4, %rd1;
        cvta.to.global.u64 %rd5, %rd2;
        add.u64 %rd5, %rd5, %rd10;

        mul.wide.u32 %rd17, %r13, %r3;
        setp.ne.u32 %p2, %r4, 0;
        mov.u32 %r14, 0;

    $L_LOOP:
        setp.ge.u32 %p3, %r14, %r2;
        @%p3 bra $L_AFTER_LOOP;

        cvt.u64.u32 %rd18, %r14;
        mul.wide.u32 %rd19, %r14, %r3;
        add.u64 %rd19, %rd19, %rd14;
        add.u64 %rd20, %rd17, %rd18;
        selp.u64 %rd21, %rd20, %rd19, %p2;
        mul.lo.u64 %rd22, %rd21, 4;
        add.u64 %rd23, %rd4, %rd22;
        ld.global.f32 %f4, [%rd23];

        mul.lo.u64 %rd24, %rd18, %rd11;
        add.u64 %rd25, %rd5, %rd24;
        ld.global.f32 %f5, [%rd25];

        fma.rn.f32 %f3, %f4, %f5, %f3;
        add.u32 %r14, %r14, 1;
        bra $L_LOOP;

    $L_AFTER_LOOP:
        mul.f32 %f6, %f3, %f1;
        setp.eq.f32 %p4, %f2, 0f00000000;
        @%p4 bra $L_STORE;
        ld.global.f32 %f7, [%rd16];
        fma.rn.f32 %f6, %f2, %f7, %f6;

    $L_STORE:
        st.global.f32 [%rd16], %f6;

    $L_EXIT:
        ret;
    }

    .visible .entry amda_strsm_f32(
        .param .u64 A_arg,
        .param .u64 B_arg,
        .param .u32 num_vecs,
        .param .u32 vec_len,
        .param .u32 lda,
        .param .u32 b_vec_stride,
        .param .u32 b_elem_stride,
        .param .u32 a_trans,
        .param .u32 backward,
        .param .u32 unit_diag,
        .param .u32 is_indirect,
        .param .f32 alpha
    )
    {
        .reg .pred %p<9>;
        .reg .f32 %f<8>;
        .reg .b32 %r<22>;
        .reg .b64 %rd<26>;

        ld.param.u64 %rd1, [A_arg];
        ld.param.u64 %rd2, [B_arg];
        ld.param.u32 %r1, [num_vecs];
        ld.param.u32 %r2, [vec_len];
        ld.param.u32 %r3, [lda];
        ld.param.u32 %r4, [b_vec_stride];
        ld.param.u32 %r5, [b_elem_stride];
        ld.param.u32 %r6, [a_trans];
        ld.param.u32 %r7, [backward];
        ld.param.u32 %r8, [unit_diag];
        ld.param.u32 %r9, [is_indirect];
        ld.param.f32 %f1, [alpha];

        mov.u32 %r10, %ctaid.x;
        mov.u32 %r11, %ntid.x;
        mov.u32 %r12, %tid.x;
        mad.lo.u32 %r13, %r10, %r11, %r12;
        setp.ge.u32 %p1, %r13, %r1;
        @%p1 bra $L_TRSM_EXIT;
        setp.eq.u32 %p1, %r2, 0;
        @%p1 bra $L_TRSM_EXIT;

        mov.u32 %r14, %ctaid.z;
        mul.wide.u32 %rd10, %r14, 8;
        setp.ne.u32 %p2, %r9, 0;
        @!%p2 bra $L_TRSM_DIRECT_PTRS;

        cvta.to.global.u64 %rd11, %rd2;
        add.u64 %rd11, %rd11, %rd10;
        ld.global.u64 %rd2, [%rd11];

        setp.eq.f32 %p3, %f1, 0f00000000;
        @%p3 bra $L_TRSM_HAVE_B;
        cvta.to.global.u64 %rd11, %rd1;
        add.u64 %rd11, %rd11, %rd10;
        ld.global.u64 %rd1, [%rd11];
        bra $L_TRSM_DIRECT_PTRS;

    $L_TRSM_DIRECT_PTRS:
        cvta.to.global.u64 %rd4, %rd1;
    $L_TRSM_HAVE_B:
        cvta.to.global.u64 %rd5, %rd2;
        mul.wide.u32 %rd12, %r13, %r4;
        mul.lo.u64 %rd12, %rd12, 4;
        add.u64 %rd5, %rd5, %rd12;
        cvt.u64.u32 %rd13, %r5;
        mul.lo.u64 %rd13, %rd13, 4;

        setp.eq.f32 %p3, %f1, 0f00000000;
        @!%p3 bra $L_TRSM_SOLVE;
        mov.u32 %r15, 0;
    $L_TRSM_ZERO_LOOP:
        setp.ge.u32 %p4, %r15, %r2;
        @%p4 bra $L_TRSM_EXIT;
        cvt.u64.u32 %rd14, %r15;
        mul.lo.u64 %rd15, %rd14, %rd13;
        add.u64 %rd15, %rd5, %rd15;
        st.global.f32 [%rd15], 0f00000000;
        add.u32 %r15, %r15, 1;
        bra $L_TRSM_ZERO_LOOP;

    $L_TRSM_SOLVE:
        setp.ne.u32 %p5, %r6, 0;
        setp.ne.u32 %p6, %r7, 0;
        setp.ne.u32 %p7, %r8, 0;

        mov.u32 %r15, 0;
    $L_TRSM_OUTER:
        setp.ge.u32 %p4, %r15, %r2;
        @%p4 bra $L_TRSM_EXIT;

        sub.u32 %r16, %r2, 1;
        sub.u32 %r16, %r16, %r15;
        selp.u32 %r17, %r16, %r15, %p6;

        cvt.u64.u32 %rd14, %r17;
        mul.lo.u64 %rd15, %rd14, %rd13;
        add.u64 %rd16, %rd5, %rd15;
        ld.global.f32 %f2, [%rd16];
        mul.f32 %f2, %f2, %f1;

        mov.u32 %r18, 0;
    $L_TRSM_INNER:
        setp.ge.u32 %p8, %r18, %r15;
        @%p8 bra $L_TRSM_AFTER_INNER;

        sub.u32 %r19, %r2, 1;
        sub.u32 %r19, %r19, %r18;
        selp.u32 %r20, %r19, %r18, %p6;

        cvt.u64.u32 %rd17, %r20;
        mul.lo.u64 %rd18, %rd17, %rd13;
        add.u64 %rd18, %rd5, %rd18;
        ld.global.f32 %f3, [%rd18];

        mul.wide.u32 %rd19, %r17, %r3;
        add.u64 %rd19, %rd19, %rd17;
        mul.wide.u32 %rd20, %r20, %r3;
        add.u64 %rd20, %rd20, %rd14;
        selp.u64 %rd21, %rd19, %rd20, %p5;
        mul.lo.u64 %rd21, %rd21, 4;
        add.u64 %rd21, %rd4, %rd21;
        ld.global.f32 %f4, [%rd21];

        neg.f32 %f5, %f4;
        fma.rn.f32 %f2, %f5, %f3, %f2;

        add.u32 %r18, %r18, 1;
        bra $L_TRSM_INNER;

    $L_TRSM_AFTER_INNER:
        @%p7 bra $L_TRSM_STORE;
        mul.wide.u32 %rd22, %r17, %r3;
        add.u64 %rd22, %rd22, %rd14;
        mul.lo.u64 %rd22, %rd22, 4;
        add.u64 %rd22, %rd4, %rd22;
        ld.global.f32 %f6, [%rd22];
        div.rn.f32 %f2, %f2, %f6;

    $L_TRSM_STORE:
        st.global.f32 [%rd16], %f2;
        add.u32 %r15, %r15, 1;
        bra $L_TRSM_OUTER;

    $L_TRSM_EXIT:
        ret;
    }
"#,
    "\0"
);

/// Clean UTF-8 PTX source slice without trailing NUL for Rust PTX parser consumers.
pub fn gemm_kernels_ptx_source() -> &'static str {
    GEMM_KERNELS_PTX.trim_end_matches('\0')
}

/// Companion lazy PTX module for ATen FP64 GEMM, Level-1 vector BLAS (`axpy`/`scal`/`copy`),
/// and FP8 rowwise/colwise (`OUTER_VEC_32F`) post-scale epilogue.
pub const EXTRA_BLAS_KERNELS_PTX: &str = concat!(
    r#"
    .version 7.8
    .target sm_80
    .address_size 64

    // One thread preserves the host reduction order and f64 accumulator.
    // kind: 0 = dot, 1 = norm, 2 = absolute sum.
    .visible .entry amda_reduce_f32(
        .param .u64 x_ptr, .param .u64 dx,
        .param .u64 y_ptr, .param .u64 dy,
        .param .u64 result, .param .u32 n, .param .u32 kind
    )
    {
        .reg .pred %p<4>;
        .reg .u32 %r<3>;
        .reg .b64 %rd<6>;
        .reg .f32 %f<3>;
        .reg .f64 %fd<4>;

        ld.param.u64 %rd1, [x_ptr];
        ld.param.u64 %rd2, [dx];
        ld.param.u64 %rd3, [y_ptr];
        ld.param.u64 %rd4, [dy];
        ld.param.u64 %rd5, [result];
        ld.param.u32 %r1, [n];
        ld.param.u32 %r2, [kind];
        mov.f64 %fd1, 0d0000000000000000;
        setp.eq.u32 %p1, %r2, 2;
        setp.eq.u32 %p2, %r2, 1;
    $L_REDUCE_LOOP:
        setp.eq.u32 %p3, %r1, 0;
        @%p3 bra $L_REDUCE_DONE;
        ld.global.f32 %f1, [%rd1];
        cvt.f64.f32 %fd2, %f1;
        @%p1 bra $L_REDUCE_ABS;
        ld.global.f32 %f2, [%rd3];
        cvt.f64.f32 %fd3, %f2;
        mul.rn.f64 %fd2, %fd2, %fd3;
        bra $L_REDUCE_ADD;
    $L_REDUCE_ABS:
        abs.f64 %fd2, %fd2;
    $L_REDUCE_ADD:
        add.rn.f64 %fd1, %fd1, %fd2;
        add.u64 %rd1, %rd1, %rd2;
        add.u64 %rd3, %rd3, %rd4;
        sub.u32 %r1, %r1, 1;
        bra $L_REDUCE_LOOP;
    $L_REDUCE_DONE:
        @%p2 sqrt.rn.f64 %fd1, %fd1;
        cvt.rn.f32.f64 %f1, %fd1;
        st.global.f32 [%rd5], %f1;
        ret;
    }

    .visible .entry amda_gemm_f64(
        .param .u64 A_ptr,
        .param .u64 B_ptr,
        .param .u64 C_ptr,
        .param .u32 m,
        .param .u32 n,
        .param .u32 k,
        .param .u32 lda,
        .param .u32 ldb,
        .param .u32 ldc,
        .param .u64 stride_a,
        .param .u64 stride_b,
        .param .u64 stride_c,
        .param .u32 trans_a,
        .param .u32 trans_b,
        .param .f64 alpha,
        .param .f64 beta
    )
    {
        .reg .pred %p<6>;
        .reg .f64 %fd<8>;
        .reg .b32 %r<22>;
        .reg .b64 %rd<28>;

        ld.param.u64 %rd1, [A_ptr];
        ld.param.u64 %rd2, [B_ptr];
        ld.param.u64 %rd3, [C_ptr];
        ld.param.u32 %r1, [m];
        ld.param.u32 %r2, [n];
        ld.param.u32 %r3, [k];
        ld.param.u32 %r4, [lda];
        ld.param.u32 %r5, [ldb];
        ld.param.u32 %r6, [ldc];
        ld.param.u64 %rd12, [stride_a];
        ld.param.u64 %rd13, [stride_b];
        ld.param.u64 %rd14, [stride_c];
        ld.param.u32 %r10, [trans_a];
        ld.param.u32 %r11, [trans_b];
        ld.param.f64 %fd1, [alpha];
        ld.param.f64 %fd2, [beta];

        mov.u32 %r12, %ctaid.x;
        mov.u32 %r13, %tid.x;
        mad.lo.u32 %r14, %r12, 16, %r13;
        mov.u32 %r12, %ctaid.y;
        mov.u32 %r13, %tid.y;
        mad.lo.u32 %r15, %r12, 16, %r13;
        mov.u32 %r16, %ctaid.z;

        setp.ge.u32 %p1, %r14, %r1;
        @%p1 bra $L_D_EXIT;
        setp.ge.u32 %p1, %r15, %r2;
        @%p1 bra $L_D_EXIT;

        cvt.u64.u32 %rd15, %r16;
        mul.lo.u64 %rd16, %rd15, %rd12;
        mul.lo.u64 %rd17, %rd15, %rd13;
        mul.lo.u64 %rd18, %rd15, %rd14;

        cvt.u64.u32 %rd19, %r14;
        cvt.u64.u32 %rd20, %r15;
        mul.wide.u32 %rd21, %r14, %r4;
        mul.wide.u32 %rd22, %r15, %r5;

        cvta.to.global.u64 %rd4, %rd1;
        cvta.to.global.u64 %rd5, %rd2;
        cvta.to.global.u64 %rd6, %rd3;

        setp.ne.u32 %p2, %r10, 0;
        setp.ne.u32 %p3, %r11, 0;

        mov.f64 %fd3, 0d0000000000000000;
        mov.u32 %r20, 0;

    $L_D_LOOP:
        setp.ge.u32 %p4, %r20, %r3;
        @%p4 bra $L_D_AFTER;

        cvt.u64.u32 %rd23, %r20;
        mul.wide.u32 %rd24, %r20, %r4;
        add.u64 %rd24, %rd24, %rd19;
        add.u64 %rd25, %rd21, %rd23;
        selp.u64 %rd26, %rd25, %rd24, %p2;
        add.u64 %rd26, %rd26, %rd16;
        mul.lo.u64 %rd7, %rd26, 8;
        add.u64 %rd8, %rd4, %rd7;
        ld.global.f64 %fd4, [%rd8];

        add.u64 %rd24, %rd22, %rd23;
        mul.wide.u32 %rd25, %r20, %r5;
        add.u64 %rd25, %rd25, %rd20;
        selp.u64 %rd27, %rd25, %rd24, %p3;
        add.u64 %rd27, %rd27, %rd17;
        mul.lo.u64 %rd9, %rd27, 8;
        add.u64 %rd10, %rd5, %rd9;
        ld.global.f64 %fd5, [%rd10];

        fma.rn.f64 %fd3, %fd4, %fd5, %fd3;
        add.u32 %r20, %r20, 1;
        bra $L_D_LOOP;

    $L_D_AFTER:
        mul.f64 %fd6, %fd3, %fd1;
        mul.wide.u32 %rd24, %r15, %r6;
        add.u64 %rd24, %rd24, %rd19;
        add.u64 %rd24, %rd24, %rd18;
        mul.lo.u64 %rd7, %rd24, 8;
        add.u64 %rd11, %rd6, %rd7;

        setp.eq.f64 %p5, %fd2, 0d0000000000000000;
        @%p5 bra $L_D_STORE;
        ld.global.f64 %fd7, [%rd11];
        fma.rn.f64 %fd6, %fd2, %fd7, %fd6;

    $L_D_STORE:
        st.global.f64 [%rd11], %fd6;

    $L_D_EXIT:
        ret;
    }

    .visible .entry amda_gemm_z64(
        .param .u64 A_ptr,
        .param .u64 B_ptr,
        .param .u64 C_ptr,
        .param .u32 m,
        .param .u32 n,
        .param .u32 k,
        .param .u32 lda,
        .param .u32 ldb,
        .param .u32 ldc,
        .param .u64 stride_a,
        .param .u64 stride_b,
        .param .u64 stride_c,
        .param .u32 trans_a,
        .param .u32 trans_b,
        .param .f64 alpha_r,
        .param .f64 alpha_i,
        .param .f64 beta_r,
        .param .f64 beta_i
    )
    {
        .reg .pred %p<9>;
        .reg .f64 %fd<18>;
        .reg .b32 %r<22>;
        .reg .b64 %rd<28>;

        ld.param.u64 %rd1, [A_ptr];
        ld.param.u64 %rd2, [B_ptr];
        ld.param.u64 %rd3, [C_ptr];
        ld.param.u32 %r1, [m];
        ld.param.u32 %r2, [n];
        ld.param.u32 %r3, [k];
        ld.param.u32 %r4, [lda];
        ld.param.u32 %r5, [ldb];
        ld.param.u32 %r6, [ldc];
        ld.param.u64 %rd12, [stride_a];
        ld.param.u64 %rd13, [stride_b];
        ld.param.u64 %rd14, [stride_c];
        ld.param.u32 %r10, [trans_a];
        ld.param.u32 %r11, [trans_b];
        ld.param.f64 %fd1, [alpha_r];
        ld.param.f64 %fd2, [alpha_i];
        ld.param.f64 %fd3, [beta_r];
        ld.param.f64 %fd4, [beta_i];

        mov.u32 %r12, %ctaid.x;
        mov.u32 %r13, %tid.x;
        mad.lo.u32 %r14, %r12, 16, %r13;
        mov.u32 %r12, %ctaid.y;
        mov.u32 %r13, %tid.y;
        mad.lo.u32 %r15, %r12, 16, %r13;
        mov.u32 %r16, %ctaid.z;

        setp.ge.u32 %p1, %r14, %r1;
        @%p1 bra $L_Z_EXIT;
        setp.ge.u32 %p1, %r15, %r2;
        @%p1 bra $L_Z_EXIT;

        cvt.u64.u32 %rd15, %r16;
        mul.lo.u64 %rd16, %rd15, %rd12;
        mul.lo.u64 %rd17, %rd15, %rd13;
        mul.lo.u64 %rd18, %rd15, %rd14;

        cvt.u64.u32 %rd19, %r14;
        cvt.u64.u32 %rd20, %r15;
        mul.wide.u32 %rd21, %r14, %r4;
        mul.wide.u32 %rd22, %r15, %r5;

        cvta.to.global.u64 %rd4, %rd1;
        cvta.to.global.u64 %rd5, %rd2;
        cvta.to.global.u64 %rd6, %rd3;

        setp.ne.u32 %p2, %r10, 0;
        setp.ne.u32 %p3, %r11, 0;
        setp.eq.u32 %p4, %r10, 2;
        setp.eq.u32 %p5, %r11, 2;

        mov.f64 %fd5, 0d0000000000000000;
        mov.f64 %fd6, 0d0000000000000000;
        mov.u32 %r20, 0;

    $L_Z_LOOP:
        setp.ge.u32 %p6, %r20, %r3;
        @%p6 bra $L_Z_AFTER;

        cvt.u64.u32 %rd23, %r20;
        mul.wide.u32 %rd24, %r20, %r4;
        add.u64 %rd24, %rd24, %rd19;
        add.u64 %rd25, %rd21, %rd23;
        selp.u64 %rd26, %rd25, %rd24, %p2;
        add.u64 %rd26, %rd26, %rd16;
        mul.lo.u64 %rd7, %rd26, 16;
        add.u64 %rd8, %rd4, %rd7;
        ld.global.f64 %fd7, [%rd8];
        ld.global.f64 %fd8, [%rd8+8];
        @%p4 neg.f64 %fd8, %fd8;

        add.u64 %rd24, %rd22, %rd23;
        mul.wide.u32 %rd25, %r20, %r5;
        add.u64 %rd25, %rd25, %rd20;
        selp.u64 %rd27, %rd25, %rd24, %p3;
        add.u64 %rd27, %rd27, %rd17;
        mul.lo.u64 %rd9, %rd27, 16;
        add.u64 %rd10, %rd5, %rd9;
        ld.global.f64 %fd9, [%rd10];
        ld.global.f64 %fd10, [%rd10+8];
        @%p5 neg.f64 %fd10, %fd10;

        fma.rn.f64 %fd5, %fd7, %fd9, %fd5;
        neg.f64 %fd11, %fd8;
        fma.rn.f64 %fd5, %fd11, %fd10, %fd5;
        fma.rn.f64 %fd6, %fd7, %fd10, %fd6;
        fma.rn.f64 %fd6, %fd8, %fd9, %fd6;

        add.u32 %r20, %r20, 1;
        bra $L_Z_LOOP;

    $L_Z_AFTER:
        mul.f64 %fd12, %fd1, %fd5;
        neg.f64 %fd11, %fd2;
        fma.rn.f64 %fd12, %fd11, %fd6, %fd12;
        mul.f64 %fd13, %fd1, %fd6;
        fma.rn.f64 %fd13, %fd2, %fd5, %fd13;

        mul.wide.u32 %rd24, %r15, %r6;
        add.u64 %rd24, %rd24, %rd19;
        add.u64 %rd24, %rd24, %rd18;
        mul.lo.u64 %rd7, %rd24, 16;
        add.u64 %rd11, %rd6, %rd7;

        setp.eq.f64 %p7, %fd3, 0d0000000000000000;
        setp.eq.f64 %p8, %fd4, 0d0000000000000000;
        and.pred %p7, %p7, %p8;
        @%p7 bra $L_Z_STORE;
        ld.global.f64 %fd14, [%rd11];
        ld.global.f64 %fd15, [%rd11+8];
        fma.rn.f64 %fd12, %fd3, %fd14, %fd12;
        neg.f64 %fd11, %fd4;
        fma.rn.f64 %fd12, %fd11, %fd15, %fd12;
        fma.rn.f64 %fd13, %fd3, %fd15, %fd13;
        fma.rn.f64 %fd13, %fd4, %fd14, %fd13;

    $L_Z_STORE:
        st.global.f64 [%rd11], %fd12;
        st.global.f64 [%rd11+8], %fd13;

    $L_Z_EXIT:
        ret;
    }

    .visible .entry amda_axpy_f32(
        .param .u32 n,
        .param .f32 alpha,
        .param .u64 x_ptr,
        .param .u64 start_x_bytes,
        .param .u64 step_x_bytes,
        .param .u64 y_ptr,
        .param .u64 start_y_bytes,
        .param .u64 step_y_bytes
    )
    {
        .reg .pred %p<2>;
        .reg .f32 %f<4>;
        .reg .b32 %r<5>;
        .reg .b64 %rd<12>;

        ld.param.u32 %r1, [n];
        mov.u32 %r2, %ctaid.x;
        mov.u32 %r3, %ntid.x;
        mov.u32 %r4, %tid.x;
        mad.lo.u32 %r2, %r2, %r3, %r4;
        setp.ge.u32 %p1, %r2, %r1;
        @%p1 bra $L_AXPY32_EXIT;

        ld.param.f32 %f1, [alpha];
        ld.param.u64 %rd1, [x_ptr];
        ld.param.u64 %rd2, [start_x_bytes];
        ld.param.u64 %rd3, [step_x_bytes];
        ld.param.u64 %rd4, [y_ptr];
        ld.param.u64 %rd5, [start_y_bytes];
        ld.param.u64 %rd6, [step_y_bytes];

        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd4, %rd4;
        cvt.u64.u32 %rd7, %r2;
        mul.lo.u64 %rd8, %rd7, %rd3;
        add.u64 %rd8, %rd8, %rd2;
        add.u64 %rd9, %rd1, %rd8;
        ld.global.f32 %f2, [%rd9];

        mul.lo.u64 %rd10, %rd7, %rd6;
        add.u64 %rd10, %rd10, %rd5;
        add.u64 %rd11, %rd4, %rd10;
        ld.global.f32 %f3, [%rd11];
        fma.rn.f32 %f3, %f1, %f2, %f3;
        st.global.f32 [%rd11], %f3;

    $L_AXPY32_EXIT:
        ret;
    }

    .visible .entry amda_scal_f32(
        .param .u32 n,
        .param .f32 alpha,
        .param .u64 x_ptr,
        .param .u64 start_x_bytes,
        .param .u64 step_x_bytes
    )
    {
        .reg .pred %p<2>;
        .reg .f32 %f<3>;
        .reg .b32 %r<5>;
        .reg .b64 %rd<7>;

        ld.param.u32 %r1, [n];
        mov.u32 %r2, %ctaid.x;
        mov.u32 %r3, %ntid.x;
        mov.u32 %r4, %tid.x;
        mad.lo.u32 %r2, %r2, %r3, %r4;
        setp.ge.u32 %p1, %r2, %r1;
        @%p1 bra $L_SCAL32_EXIT;

        ld.param.f32 %f1, [alpha];
        ld.param.u64 %rd1, [x_ptr];
        ld.param.u64 %rd2, [start_x_bytes];
        ld.param.u64 %rd3, [step_x_bytes];

        cvta.to.global.u64 %rd1, %rd1;
        cvt.u64.u32 %rd4, %r2;
        mul.lo.u64 %rd5, %rd4, %rd3;
        add.u64 %rd5, %rd5, %rd2;
        add.u64 %rd6, %rd1, %rd5;
        ld.global.f32 %f2, [%rd6];
        mul.f32 %f2, %f1, %f2;
        st.global.f32 [%rd6], %f2;

    $L_SCAL32_EXIT:
        ret;
    }

    .visible .entry amda_copy_f32(
        .param .u32 n,
        .param .u64 x_ptr,
        .param .u64 start_x_bytes,
        .param .u64 step_x_bytes,
        .param .u64 y_ptr,
        .param .u64 start_y_bytes,
        .param .u64 step_y_bytes
    )
    {
        .reg .pred %p<2>;
        .reg .f32 %f<2>;
        .reg .b32 %r<5>;
        .reg .b64 %rd<12>;

        ld.param.u32 %r1, [n];
        mov.u32 %r2, %ctaid.x;
        mov.u32 %r3, %ntid.x;
        mov.u32 %r4, %tid.x;
        mad.lo.u32 %r2, %r2, %r3, %r4;
        setp.ge.u32 %p1, %r2, %r1;
        @%p1 bra $L_COPY32_EXIT;

        ld.param.u64 %rd1, [x_ptr];
        ld.param.u64 %rd2, [start_x_bytes];
        ld.param.u64 %rd3, [step_x_bytes];
        ld.param.u64 %rd4, [y_ptr];
        ld.param.u64 %rd5, [start_y_bytes];
        ld.param.u64 %rd6, [step_y_bytes];

        cvta.to.global.u64 %rd1, %rd1;
        cvta.to.global.u64 %rd4, %rd4;
        cvt.u64.u32 %rd7, %r2;
        mul.lo.u64 %rd8, %rd7, %rd3;
        add.u64 %rd8, %rd8, %rd2;
        add.u64 %rd9, %rd1, %rd8;
        ld.global.f32 %f1, [%rd9];

        mul.lo.u64 %rd10, %rd7, %rd6;
        add.u64 %rd10, %rd10, %rd5;
        add.u64 %rd11, %rd4, %rd10;
        st.global.f32 [%rd11], %f1;

    $L_COPY32_EXIT:
        ret;
    }

    .visible .entry amda_lt_rowwise_scale(
        .param .u64 d_ptr,
        .param .u32 m,
        .param .u32 n,
        .param .u32 ldc,
        .param .u64 stride_c,
        .param .u64 a_scale_ptr,
        .param .u64 b_scale_ptr,
        .param .u32 a_vec,
        .param .u32 b_vec,
        .param .u32 out_kind,
        .param .u64 bias_ptr,
        .param .u32 flags
    )
    {
        .reg .pred %p<10>;
        .reg .b16 %h<2>;
        .reg .f32 %f<10>;
        .reg .b32 %r<16>;
        .reg .b64 %rd<18>;

        ld.param.u32 %r1, [m];
        ld.param.u32 %r2, [n];
        mov.u32 %r3, %ctaid.x;
        mov.u32 %r4, %tid.x;
        mad.lo.u32 %r5, %r3, 16, %r4;
        mov.u32 %r3, %ctaid.y;
        mov.u32 %r4, %tid.y;
        mad.lo.u32 %r6, %r3, 16, %r4;
        mov.u32 %r7, %ctaid.z;

        setp.ge.u32 %p1, %r5, %r1;
        @%p1 bra $L_RS_EXIT;
        setp.ge.u32 %p1, %r6, %r2;
        @%p1 bra $L_RS_EXIT;

        ld.param.u64 %rd1, [d_ptr];
        ld.param.u32 %r8, [ldc];
        ld.param.u64 %rd2, [stride_c];
        ld.param.u64 %rd3, [a_scale_ptr];
        ld.param.u64 %rd4, [b_scale_ptr];
        ld.param.u32 %r9, [a_vec];
        ld.param.u32 %r10, [b_vec];
        ld.param.u32 %r11, [out_kind];
        ld.param.u64 %rd5, [bias_ptr];
        ld.param.u32 %r12, [flags];

        cvta.to.global.u64 %rd1, %rd1;
        cvt.u64.u32 %rd6, %r7;
        mul.lo.u64 %rd6, %rd6, %rd2;
        mul.wide.u32 %rd7, %r6, %r8;
        cvt.u64.u32 %rd8, %r5;
        add.u64 %rd7, %rd7, %rd8;
        add.u64 %rd7, %rd7, %rd6;

        setp.eq.u32 %p2, %r11, 0;
        setp.eq.u32 %p3, %r11, 1;
        @%p2 bra $L_RS_LD_F32;
        @%p3 bra $L_RS_LD_F16;
        mul.lo.u64 %rd9, %rd7, 2;
        add.u64 %rd10, %rd1, %rd9;
        ld.global.u16 %h1, [%rd10];
        cvt.u32.u16 %r13, %h1;
        shl.b32 %r13, %r13, 16;
        mov.b32 %f1, %r13;
        bra $L_RS_SCALE;

    $L_RS_LD_F32:
        mul.lo.u64 %rd9, %rd7, 4;
        add.u64 %rd10, %rd1, %rd9;
        ld.global.f32 %f1, [%rd10];
        bra $L_RS_SCALE;

    $L_RS_LD_F16:
        mul.lo.u64 %rd9, %rd7, 2;
        add.u64 %rd10, %rd1, %rd9;
        ld.global.u16 %h1, [%rd10];
        cvt.f32.f16 %f1, %h1;

    $L_RS_SCALE:
        mov.f32 %f2, 0f3F800000;
        setp.eq.u64 %p4, %rd3, 0;
        @%p4 bra $L_RS_B;
        cvta.to.global.u64 %rd11, %rd3;
        setp.ne.u32 %p5, %r9, 0;
        selp.u32 %r14, %r5, 0, %p5;
        mul.wide.u32 %rd12, %r14, 4;
        add.u64 %rd11, %rd11, %rd12;
        ld.global.f32 %f2, [%rd11];

    $L_RS_B:
        mov.f32 %f3, 0f3F800000;
        setp.eq.u64 %p4, %rd4, 0;
        @%p4 bra $L_RS_MUL;
        cvta.to.global.u64 %rd13, %rd4;
        setp.ne.u32 %p5, %r10, 0;
        selp.u32 %r14, %r6, 0, %p5;
        mul.wide.u32 %rd14, %r14, 4;
        add.u64 %rd13, %rd13, %rd14;
        ld.global.f32 %f3, [%rd13];

    $L_RS_MUL:
        mul.f32 %f1, %f1, %f2;
        mul.f32 %f1, %f1, %f3;

        and.b32 %r14, %r12, 16;
        setp.eq.u32 %p6, %r14, 0;
        @%p6 bra $L_RS_ACT;
        cvta.to.global.u64 %rd15, %rd5;
        and.b32 %r14, %r12, 128;
        setp.ne.u32 %p7, %r14, 0;
        selp.u32 %r15, %r6, %r5, %p7;
        shr.u32 %r14, %r12, 5;
        and.b32 %r14, %r14, 3;
        setp.eq.u32 %p8, %r14, 0;
        setp.eq.u32 %p9, %r14, 1;
        @%p8 bra $L_RS_BIAS_F32;
        @%p9 bra $L_RS_BIAS_F16;
        mul.wide.u32 %rd16, %r15, 2;
        add.u64 %rd15, %rd15, %rd16;
        ld.global.u16 %h1, [%rd15];
        cvt.u32.u16 %r13, %h1;
        shl.b32 %r13, %r13, 16;
        mov.b32 %f4, %r13;
        add.f32 %f1, %f1, %f4;
        bra $L_RS_ACT;

    $L_RS_BIAS_F32:
        mul.wide.u32 %rd16, %r15, 4;
        add.u64 %rd15, %rd15, %rd16;
        ld.global.f32 %f4, [%rd15];
        add.f32 %f1, %f1, %f4;
        bra $L_RS_ACT;

    $L_RS_BIAS_F16:
        mul.wide.u32 %rd16, %r15, 2;
        add.u64 %rd15, %rd15, %rd16;
        ld.global.u16 %h1, [%rd15];
        cvt.f32.f16 %f4, %h1;
        add.f32 %f1, %f1, %f4;

    $L_RS_ACT:
        and.b32 %r14, %r12, 15;
        setp.eq.u32 %p6, %r14, 1;
        @%p6 bra $L_RS_RELU;
        bra $L_RS_STORE;

    $L_RS_RELU:
        max.f32 %f1, %f1, 0f00000000;

    $L_RS_STORE:
        @%p2 bra $L_RS_ST_F32;
        @%p3 bra $L_RS_ST_F16;
        mov.b32 %r13, %f1;
        add.u32 %r13, %r13, 32767;
        shr.u32 %r13, %r13, 16;
        cvt.u16.u32 %h1, %r13;
        st.global.u16 [%rd10], %h1;
        bra $L_RS_EXIT;

    $L_RS_ST_F32:
        st.global.f32 [%rd10], %f1;
        bra $L_RS_EXIT;

    $L_RS_ST_F16:
        cvt.rn.f16.f32 %h1, %f1;
        st.global.u16 [%rd10], %h1;

    $L_RS_EXIT:
        ret;
    }
"#,
    "\0"
);
