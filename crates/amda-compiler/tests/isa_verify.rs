use amda_compiler::{
    compile_llvm_ir_to_hsaco, compile_tier0_native, disassemble_hsaco_with_objdump, lower_ptx_to_ir,
    parse_ptx, validate_llvm_ir, verify_encoded_machine_code, CompileTier, Compiler,
    LlvmToolchain, TierPolicy, WaveMode,
};
use amda_elf::IsaTarget;

const VECTOR_ADD_PTX: &str = r#"
    .version 7.8
    .target sm_80
    .address_size 64

    .visible .entry vector_add(
        .param .u64 vector_add_param_0,
        .param .u64 vector_add_param_1,
        .param .u64 vector_add_param_2,
        .param .u32 vector_add_param_3
    )
    {
        .reg .pred %p<2>;
        .reg .f32 %f<4>;
        .reg .b32 %r<6>;
        .reg .b64 %rd<10>;

        ld.param.u64 %rd1, [vector_add_param_0];
        ld.param.u64 %rd2, [vector_add_param_1];
        ld.param.u64 %rd3, [vector_add_param_2];
        ld.param.u32 %r1, [vector_add_param_3];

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

const WARP_REDUCE_PTX: &str = r#"
    .version 7.8
    .target sm_80
    .address_size 64

    .visible .entry warp_reduce(
        .param .u64 in_ptr,
        .param .u64 out_ptr,
        .param .u32 n
    )
    {
        .shared .align 4 .b8 smem[128];
        .reg .pred %p<2>;
        .reg .f32 %f<8>;
        .reg .b32 %r<10>;
        .reg .b64 %rd<6>;

        ld.param.u64 %rd1, [in_ptr];
        ld.param.u64 %rd2, [out_ptr];
        ld.param.u32 %r1, [n];

        mov.u32 %r2, %ctaid.x;
        mov.u32 %r3, %ntid.x;
        mov.u32 %r4, %tid.x;
        mad.lo.s32 %r5, %r2, %r3, %r4;

        mov.f32 %f1, 0f00000000;
        setp.lt.u32 %p1, %r5, %r1;
        @!%p1 bra $L_SHFL;

        cvta.to.global.u64 %rd3, %rd1;
        mul.wide.u32 %rd4, %r5, 4;
        add.u64 %rd5, %rd3, %rd4;
        ld.global.f32 %f1, [%rd5];

    $L_SHFL:
        shfl.sync.down.b32 %f2, %f1, 16, 31, 0xffffffff;
        add.f32 %f1, %f1, %f2;
        shfl.sync.down.b32 %f2, %f1, 8, 31, 0xffffffff;
        add.f32 %f1, %f1, %f2;
        shfl.sync.down.b32 %f2, %f1, 4, 31, 0xffffffff;
        add.f32 %f1, %f1, %f2;
        shfl.sync.down.b32 %f2, %f1, 2, 31, 0xffffffff;
        add.f32 %f1, %f1, %f2;
        shfl.sync.down.b32 %f2, %f1, 1, 31, 0xffffffff;
        add.f32 %f1, %f1, %f2;

        and.b32 %r6, %r4, 31;
        shr.u32 %r7, %r4, 5;
        setp.eq.u32 %p1, %r6, 0;
        @!%p1 bra $L_SYNC;
        mov.u32 %r8, smem;
        mul.lo.u32 %r9, %r7, 4;
        add.u32 %r8, %r8, %r9;
        st.shared.f32 [%r8], %f1;

    $L_SYNC:
        bar.sync 0;
        setp.eq.u32 %p1, %r4, 0;
        @!%p1 bra $L_END;

        mov.u32 %r8, smem;
        ld.shared.f32 %f3, [%r8];
        cvta.to.global.u64 %rd3, %rd2;
        atom.global.add.f32 %f4, [%rd3], %f3;

    $L_END:
        ret;
    }
"#;

const ROW_SOFTMAX_PTX: &str = r#"
    .version 7.8
    .target sm_80
    .address_size 64

    .visible .entry row_softmax(
        .param .u64 in_ptr,
        .param .u64 out_ptr,
        .param .u64 flag_ptr
    )
    {
        .reg .pred %p<3>;
        .reg .f32 %f<10>;
        .reg .b32 %r<8>;
        .reg .b64 %rd<8>;

        ld.param.u64 %rd1, [in_ptr];
        ld.param.u64 %rd2, [out_ptr];
        ld.param.u64 %rd3, [flag_ptr];

        mov.u32 %r1, %ctaid.x;
        mov.u32 %r2, %ntid.x;
        mov.u32 %r3, %tid.x;
        mad.lo.s32 %r4, %r1, %r2, %r3;

        cvta.to.global.u64 %rd4, %rd1;
        mul.wide.u32 %rd5, %r4, 4;
        add.u64 %rd6, %rd4, %rd5;
        ld.global.f32 %f1, [%rd6];

        mov.f32 %f2, %f1;
        shfl.sync.bfly.b32 %f3, %f2, 16, 31, 0xffffffff;
        max.f32 %f2, %f2, %f3;
        shfl.sync.bfly.b32 %f3, %f2, 8, 31, 0xffffffff;
        max.f32 %f2, %f2, %f3;
        shfl.sync.bfly.b32 %f3, %f2, 4, 31, 0xffffffff;
        max.f32 %f2, %f2, %f3;
        shfl.sync.bfly.b32 %f3, %f2, 2, 31, 0xffffffff;
        max.f32 %f2, %f2, %f3;
        shfl.sync.bfly.b32 %f3, %f2, 1, 31, 0xffffffff;
        max.f32 %f2, %f2, %f3;

        sub.f32 %f4, %f1, %f2;
        mul.f32 %f5, %f4, 0f3fb8aa3b;
        ex2.approx.f32 %f6, %f5;

        mov.f32 %f7, %f6;
        shfl.sync.bfly.b32 %f3, %f7, 16, 31, 0xffffffff;
        add.f32 %f7, %f7, %f3;
        shfl.sync.bfly.b32 %f3, %f7, 8, 31, 0xffffffff;
        add.f32 %f7, %f7, %f3;
        shfl.sync.bfly.b32 %f3, %f7, 4, 31, 0xffffffff;
        add.f32 %f7, %f7, %f3;
        shfl.sync.bfly.b32 %f3, %f7, 2, 31, 0xffffffff;
        add.f32 %f7, %f7, %f3;
        shfl.sync.bfly.b32 %f3, %f7, 1, 31, 0xffffffff;
        add.f32 %f7, %f7, %f3;

        rcp.rn.f32 %f8, %f7;
        mul.f32 %f9, %f6, %f8;

        cvta.to.global.u64 %rd4, %rd2;
        add.u64 %rd7, %rd4, %rd5;
        st.global.f32 [%rd7], %f9;

        setp.gt.f32 %p1, %f9, 0f00000000;
        vote.sync.any.pred %p2, %p1, 0xffffffff;
        setp.eq.u32 %p1, %r3, 0;
        @!%p1 bra $L_DONE;
        selp.u32 %r5, 1, 0, %p2;
        cvta.to.global.u64 %rd4, %rd3;
        mul.wide.u32 %rd5, %r1, 4;
        add.u64 %rd6, %rd4, %rd5;
        st.global.u32 [%rd6], %r5;

    $L_DONE:
        ret;
    }
"#;

const SAXPY_PTX: &str = r#"
    .version 7.8
    .target sm_80
    .address_size 64

    .visible .entry saxpy(
        .param .f32 saxpy_param_a,
        .param .u64 saxpy_param_x,
        .param .u64 saxpy_param_y,
        .param .u32 saxpy_param_n
    )
    {
        .reg .pred %p<2>;
        .reg .f32 %f<5>;
        .reg .b32 %r<6>;
        .reg .b64 %rd<8>;

        ld.param.f32 %f1, [saxpy_param_a];
        ld.param.u64 %rd1, [saxpy_param_x];
        ld.param.u64 %rd2, [saxpy_param_y];
        ld.param.u32 %r1, [saxpy_param_n];

        mov.u32 %r2, %ctaid.x;
        mov.u32 %r3, %ntid.x;
        mov.u32 %r4, %tid.x;
        mad.lo.s32 %r5, %r2, %r3, %r4;
        setp.ge.s32 %p1, %r5, %r1;
        @%p1 bra $L_DONE;

        cvta.to.global.u64 %rd3, %rd1;
        cvta.to.global.u64 %rd4, %rd2;
        mul.wide.s32 %rd5, %r5, 4;
        add.s64 %rd6, %rd3, %rd5;
        add.s64 %rd7, %rd4, %rd5;
        ld.global.f32 %f2, [%rd6];
        ld.global.f32 %f3, [%rd7];
        fma.rn.f32 %f4, %f1, %f2, %f3;
        st.global.f32 [%rd7], %f4;

    $L_DONE:
        ret;
    }
"#;

const SHARED_REDUCE_PTX: &str = r#"
    .version 7.8
    .target sm_80
    .address_size 64

    .visible .entry shared_reduce(
        .param .u64 in_ptr,
        .param .u64 out_ptr
    )
    {
        .shared .align 4 .b8 smem[1024];
        .reg .f32 %f<4>;
        .reg .b32 %r<6>;
        .reg .b64 %rd<7>;

        ld.param.u64 %rd1, [in_ptr];
        ld.param.u64 %rd2, [out_ptr];

        mov.u32 %r1, %tid.x;
        mov.u32 %r2, smem;
        mul.lo.s32 %r3, %r1, 4;
        add.s32 %r4, %r2, %r3;

        cvta.to.global.u64 %rd3, %rd1;
        mul.wide.s32 %rd4, %r1, 4;
        add.s64 %rd5, %rd3, %rd4;
        ld.global.f32 %f1, [%rd5];
        st.shared.f32 [%r4], %f1;
        bar.sync 0;

        ld.shared.f32 %f2, [%r4];
        cvta.to.global.u64 %rd6, %rd2;
        add.s64 %rd5, %rd6, %rd4;
        st.global.f32 [%rd5], %f2;
        ret;
    }
"#;

#[test]
fn verify_tier0_isa_and_tier1_llvm_ir_across_targets() {
    let targets = [IsaTarget::Gfx1100, IsaTarget::Gfx1103, IsaTarget::Gfx942];
    let kernels = [
        ("vector_add", VECTOR_ADD_PTX, false, false),
        ("saxpy", SAXPY_PTX, false, false),
        ("shared_reduce", SHARED_REDUCE_PTX, true, false),
        ("warp_reduce", WARP_REDUCE_PTX, true, true),
        ("row_softmax", ROW_SOFTMAX_PTX, false, true),
    ];

    let compiler = Compiler::with_cache_dir(None);
    let toolchain = LlvmToolchain::discover();

    for &target in &targets {
        for &(name, ptx_src, is_shared, uses_warp) in &kernels {
            // 1. Tier 1 SSA LLVM IR verification
            let art1 = compiler
                .compile_ptx_with_policy(ptx_src, target, TierPolicy::ForceTier1)
                .expect("Tier 1 compile should succeed");
            assert_eq!(art1.tier, CompileTier::Tier1Optimizing);
            let llvm = art1.llvm_ir.as_deref().expect("Tier 1 must produce LLVM IR");
            validate_llvm_ir(llvm).unwrap_or_else(|e| {
                panic!("LLVM IR validation failed for {name} on {target}: {e}\n{llvm}")
            });

            assert!(llvm.contains("alloca "));
            assert!(llvm.contains("addrspace(5)"));
            assert!(llvm.contains("load "));
            assert!(llvm.contains("store "));
            assert!(llvm.contains("ret void"));

            match name {
                "vector_add" => {
                    assert!(llvm.contains("fadd float"));
                    assert!(llvm.contains("icmp "));
                    assert!(llvm.contains("br i1"));
                }
                "saxpy" => {
                    assert!(llvm.contains("call float @llvm.fma.f32"));
                    assert!(llvm.contains("icmp "));
                    assert!(llvm.contains("br i1"));
                }
                "shared_reduce" => {
                    assert!(llvm.contains("call void @llvm.amdgcn.s.barrier()"));
                    assert!(llvm.contains("addrspace(3)"));
                }
                "warp_reduce" => {
                    assert!(llvm.contains("call i32 @llvm.amdgcn.ds.bpermute("));
                    assert!(llvm.contains("call void @llvm.amdgcn.s.barrier()"));
                    assert!(llvm.contains("atomicrmw fadd ptr addrspace(1)"));
                }
                "row_softmax" => {
                    assert!(llvm.contains("call float @llvm.exp2.f32("));
                    assert!(llvm.contains("fdiv arcp afn float 1.0,"));
                    assert!(llvm.contains("call i32 @llvm.amdgcn.update.dpp.i32("));
                    assert!(llvm.contains("call i32 @llvm.amdgcn.ds.swizzle("));
                    if target.native_wave_size() == 32 {
                        assert!(llvm.contains("call i32 @llvm.amdgcn.ballot.i32("));
                    } else {
                        assert!(llvm.contains("call i64 @llvm.amdgcn.ballot.i64("));
                    }
                }
                _ => unreachable!(),
            }

            if uses_warp && !target.is_rdna() {
                assert!(
                    llvm.contains("EmulatedWave32OnWave64"),
                    "missing Wave32-on-Wave64 legalization on {target} for {name}"
                );
            }

            if toolchain.has_codegen_tools() {
                let hsaco = compile_llvm_ir_to_hsaco(llvm, target)
                    .unwrap_or_else(|e| panic!("llc/ld.lld failed for {name} on {target}: {e}"));
                assert!(!hsaco.is_empty());
            }

            // 2. Tier 0 Native ISA & Binary Decoder verification
            let ptx = parse_ptx(ptx_src).expect("PTX parse should succeed");
            let ir = lower_ptx_to_ir(&ptx, target).expect("IR lowering should succeed");
            if uses_warp && !target.is_rdna() {
                assert_eq!(ir.kernels[0].wave_mode, WaveMode::EmulatedWave32OnWave64);
            }
            let native = compile_tier0_native(&ir, target).expect("Tier 0 codegen should succeed");
            assert_eq!(native.kernels.len(), 1);
            let k = &native.kernels[0];
            assert_eq!(k.name, name);

            let decoded = verify_encoded_machine_code(&k.machine_code, target).unwrap_or_else(|e| {
                panic!(
                    "binary machine code verification failed for {name} on {target}: {e}\n{}",
                    k.disasm
                )
            });
            assert!(!decoded.is_empty());
            assert!(k.disasm.contains("s_endpgm"));

            if !is_shared && !uses_warp {
                // 64-bit VOP3B carry chain for pointer arithmetic
                assert!(
                    k.disasm.contains("v_add_co_u32"),
                    "missing v_add_co_u32 for {name} on {target}:\n{}",
                    k.disasm
                );
                assert!(
                    k.disasm.contains("v_add_co_ci_u32"),
                    "missing v_add_co_ci_u32 for {name} on {target}:\n{}",
                    k.disasm
                );

                // EXEC-mask SIMT divergence save / mask / branch / restore
                if target.native_wave_size() == 32 {
                    assert!(k.disasm.contains("s_mov_b32 s9, exec_lo"));
                    assert!(k.disasm.contains("s_andn2_b32 exec_lo, exec_lo, vcc_lo"));
                    assert!(k.disasm.contains("s_cbranch_execz"));
                    assert!(k.disasm.contains("s_or_b32 exec_lo, exec_lo, s9"));
                } else {
                    assert!(k.disasm.contains("s_mov_b64 s[8:9], exec"));
                    assert!(k.disasm.contains("s_andn2_b64 exec, exec, vcc"));
                    assert!(k.disasm.contains("s_cbranch_execz"));
                    assert!(k.disasm.contains("s_or_b64 exec, exec, s[8:9]"));
                }
            } else if name == "shared_reduce" {
                assert!(k.disasm.contains("ds_write_b32"));
                assert!(k.disasm.contains("ds_read_b32"));
                assert!(k.disasm.contains("s_barrier"));
            } else if name == "warp_reduce" {
                assert!(k.disasm.contains("ds_bpermute_b32"));
                assert!(k.disasm.contains("global_atomic_add_u32"));
                assert!(k.disasm.contains("s_barrier"));
            } else if name == "row_softmax" {
                assert!(k.disasm.contains("v_exp_f32"));
                assert!(k.disasm.contains("v_rcp_f32"));
                assert!(k.disasm.contains("ds_bpermute_b32"));
            }

            // 3. Tier 0 HSACO packaging + optional llvm-objdump verification
            let art0 = compiler
                .compile_ptx_with_policy(ptx_src, target, TierPolicy::ForceTier0)
                .expect("Tier 0 HSACO compile should succeed");
            assert_eq!(art0.tier, CompileTier::Tier0Fast);
            let objdump_res = disassemble_hsaco_with_objdump(&art0.hsaco, target)
                .unwrap_or_else(|e| panic!("llvm-objdump rejected {name} on {target}: {e}"));
            if let Some(txt) = objdump_res {
                assert!(!txt.is_empty());
            }
        }
    }
}

#[test]
fn verify_sm61_ggml_ptx_llvm_ir_and_hsaco_codegen() {
    let ptx = r#"
        .version 8.0
        .target sm_61
        .address_size 64
        .file 1 "ggml-cuda/mmvq.cu"

        .const .align 4 .u32 c_scales[4] = { 2, 4, 6, 8 };
        .global .align 1 .b8 kvalues_iq4nl[16] = {
            129, 146, 169, 189, 206, 222, 236, 248,
            1, 13, 25, 38, 53, 69, 89, 113
        };

        .visible .entry ggml_sm61_probe(
            .param .u64 out_ptr
        )
        .reqntid 32, 1, 1
        .maxntid 64, 1, 1
        {
            .pragma "nounroll";
            .reg .pred %p<6>;
            .reg .b16 %h<4>;
            .reg .b32 %r<32>;
            .reg .b64 %rd<16>;
            .reg .f32 %f<8>;

            .loc 1 42 5
            ld.param.u64 %rd1, [out_ptr];
            cvta.to.global.u64 %rd2, %rd1;

            // Tuple unpack / repack + carry arithmetic
            mov.b64 {%r1, %r2}, %rd2;
            add.cc.u32 %r1, %r1, 0;
            addc.u32 %r2, %r2, 0;
            mov.b64 %rd3, {%r1, %r2};

            // Constant & initialized .global table lookups
            mov.u32 %r3, %tid.x;
            and.b32 %r4, %r3, 3;
            mul.wide.u32 %rd4, %r4, 4;
            mov.u64 %rd5, c_scales;
            add.u64 %rd6, %rd5, %rd4;
            ld.const.u32 %r5, [%rd6];

            and.b32 %r6, %r3, 15;
            cvt.u64.u32 %rd7, %r6;
            mov.u64 %rd8, kvalues_iq4nl;
            add.u64 %rd9, %rd8, %rd7;
            ld.global.nc.s8 %r7, [%rd9];

            // lop3, clz, popc, brev, mul.hi, sad, not, cnot
            lop3.b32 %r8, %r5, %r6, 0x0f, 0xca;
            clz.b32 %r9, %r8;
            popc.b32 %r10, %r8;
            brev.b32 %r11, %r8;
            mul.hi.u32 %r12, %r5, 0x80000000;
            sad.s32 %r13, %r7, 0, %r10;
            not.b32 %r14, %r9;
            cnot.b32 %r15, %r12;

            // Packed f16x2 + cvt.rni + cvt.sat + cycle counter
            cvt.rn.f32.u32 %f1, %r5;
            mov.f32 %f2, 0f3f000000;
            cvt.rn.f16x2.f32 %r16, %f1, %f2;
            fma.rn.f16x2 %r17, %r16, %r16, %r16;
            add.sat.f16x2 %r18, %r17, %r16;
            cvt.rni.s32.f32 %r19, %f1;
            cvt.sat.u8.s32 %r20, %r13;
            mov.u64 %rd10, %clock64;

            // Dual-pred setp + combiner + sub-warp shfl width=16 + lanemask
            setp.lt.u32 %p1|%p2, %r3, 16;
            setp.gt.and.s32 %p3, %r19, 0, %p1;
            mov.u32 %r21, %lanemask_lt;
            shfl.sync.bfly.b32 %r22, %r5, 1, 0x101f, 0xffffffff;
            add.u32 %r23, %r22, %r20;
            add.u32 %r23, %r23, %r11;
            add.u32 %r23, %r23, %r14;
            add.u32 %r23, %r23, %r15;
            add.u32 %r23, %r23, %r18;
            add.u32 %r23, %r23, %r21;

            mul.wide.u32 %rd11, %r3, 4;
            add.u64 %rd12, %rd3, %rd11;
            st.volatile.global.u32 [%rd12], %r23;
            ret;
        }
    "#;

    let parsed = parse_ptx(ptx).expect("sm_61 PTX should parse");
    for target in [IsaTarget::Gfx942, IsaTarget::Gfx1100] {
        let ir = lower_ptx_to_ir(&parsed, target).expect("sm_61 PTX should lower");
        let bytes = ir.to_bytes();
        let round = amda_compiler::IrModule::from_bytes(&bytes).expect("IR roundtrip");
        assert_eq!(ir, round);

        let llvm_ir = amda_compiler::emit_llvm_ir(&ir, target);
        validate_llvm_ir(&llvm_ir).unwrap_or_else(|e| {
            panic!("invalid LLVM IR for {target}: {e}\n{llvm_ir}");
        });
        assert!(llvm_ir.contains("@__amda_const_ggml_sm61_probe"));
        assert!(llvm_ir.contains("@llvm.ctlz.i32"));
        assert!(llvm_ir.contains("@llvm.ctpop.i32"));
        assert!(llvm_ir.contains("@llvm.bitreverse.i32"));
        assert!(llvm_ir.contains("@llvm.fma.v2f16"));
        assert!(llvm_ir.contains("@llvm.rint.f32"));
        assert!(llvm_ir.contains("@llvm.readcyclecounter"));
        assert!(llvm_ir.contains("store volatile i32"));

        let tc = LlvmToolchain::discover();
        if tc.has_codegen_tools() {
            let hsaco = compile_llvm_ir_to_hsaco(&llvm_ir, target)
                .unwrap_or_else(|e| panic!("llc/lld rejected sm_61 IR on {target}: {e}\n{llvm_ir}"));
            let parsed_elf = amda_elf::parse_hsaco(&hsaco).expect("HSACO must parse");
            assert_eq!(parsed_elf.isa, target);
            assert!(parsed_elf.sections.iter().any(|s| s.name == ".rodata" && !s.data.is_empty()));
        }
    }
}

#[test]
fn bfi_b64_full_width_and_oob_shifts_emit_poison_free_llvm_ir() {
    let ptx = r#"
        .version 7.8
        .target sm_61
        .address_size 64

        .visible .entry poison_free_bfi64(
            .param .u64 p_out,
            .param .s32 p_nb32
        )
        {
            .reg .pred %p<3>;
            .reg .b32 %r<8>;
            .reg .b64 %rd<10>;

            ld.param.u64 %rd0, [p_out];
            ld.param.s32 %r0, [p_nb32];
            cvt.s64.s32 %rd1, %r0;

            mov.u32 %r1, %ctaid.x;
            cvt.u64.u32 %rd2, %r1;
            mov.u32 %r2, %tid.x;
            cvt.u64.u32 %rd3, %r2;
            and.b64 %rd4, %rd3, 7;

            // Exact ggml-cuda dequantize_block_q4_0 pattern (`len = 32` and `len = 64`):
            bfi.b64 %rd5, %rd2, %rd4, 3, 32;
            bfi.b32 %r3, %r1, %r2, 3, 32;
            bfe.s64 %rd6, %rd5, 3, 61;
            shl.b32 %r4, %r3, 32;
            shr.u64 %rd7, %rd6, 64;

            setp.ge.s64 %p1, %rd5, %rd1;
            @%p1 bra $L_DONE;

            add.u64 %rd8, %rd5, %rd7;
            cvt.u64.u32 %rd9, %r4;
            add.u64 %rd8, %rd8, %rd9;
            cvta.to.global.u64 %rd0, %rd0;
            st.global.u64 [%rd0], %rd8;

        $L_DONE:
            ret;
        }
    "#;

    let parsed = parse_ptx(ptx).expect("bfi64 PTX should parse");
    for target in [IsaTarget::Gfx942, IsaTarget::Gfx1100] {
        let ir = lower_ptx_to_ir(&parsed, target).expect("bfi64 PTX should lower");
        let llvm_ir = amda_compiler::emit_llvm_ir(&ir, target);
        validate_llvm_ir(&llvm_ir).unwrap_or_else(|e| {
            panic!("invalid LLVM IR for {target}: {e}\n{llvm_ir}");
        });
        assert!(
            !llvm_ir.contains("shl i32 1, 32"),
            "must never emit poison shl i32 1, 32:\n{llvm_ir}"
        );
        assert!(
            !llvm_ir.contains("shl i64 1, 64"),
            "must never emit poison shl i64 1, 64:\n{llvm_ir}"
        );
    }
}

#[test]
fn tile_gemm_module_compiles_to_mfma_hsaco_with_ptx_compatible_metadata() {
    let compiler = amda_compiler::Compiler::with_cache_dir(None);
    // Targets without matrix cores (`gfx1030`) must refuse so cuBLAS falls back to portable PTX kernels.
    assert!(compiler.compile_tile_gemm_module(IsaTarget::Gfx1030).is_err());
    let tc = amda_compiler::LlvmToolchain::discover();
    if std::env::var("AMDA_DISABLE_EXTERNAL_LLVM").as_deref() != Ok("1") {
        if let Some(llc) = &tc.llc {
            let ir = amda_compiler::emit_tile_gemm_module_llvm_ir(
                IsaTarget::Gfx942,
                Some(amda_compiler::Bf16OperandAbi::I16),
            )
            .expect("gfx942 tile llvm ir");
            let pid = std::process::id();
            let tmp_ll = std::env::temp_dir().join(format!("amda_tile_verify_{pid}.ll"));
            let tmp_bc = std::env::temp_dir().join(format!("amda_tile_verify_{pid}.bc"));
            std::fs::write(&tmp_ll, &ir).expect("write temp ll");
            let llc_in = if let Some(opt) = &tc.opt {
                let opt_out = std::process::Command::new(opt)
                    .args(["-O2"])
                    .arg(&tmp_ll)
                    .arg("-o")
                    .arg(&tmp_bc)
                    .output()
                    .expect("spawn opt");
                assert!(
                    opt_out.status.success(),
                    "opt rejected tile module:\n{}",
                    String::from_utf8_lossy(&opt_out.stderr)
                );
                &tmp_bc
            } else {
                &tmp_ll
            };
            let out = std::process::Command::new(llc)
                .args(["-march=amdgcn", "-mcpu=gfx942", "-O2", "-o", "-"])
                .arg(llc_in)
                .output()
                .expect("spawn llc");
            let _ = std::fs::remove_file(&tmp_ll);
            let _ = std::fs::remove_file(&tmp_bc);
            assert!(
                out.status.success(),
                "llc rejected tile module:\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
            let asm = String::from_utf8_lossy(&out.stdout);
            assert!(asm.contains("v_mfma_f32_16x16x16"), "missing MFMA in asm");
            assert!(asm.contains("v_mfma_f32_16x16x32_fp8_fp8"), "missing fp8_fp8 MFMA in asm");
            assert!(asm.contains("v_mfma_f32_16x16x32_fp8_bf8"), "missing fp8_bf8 MFMA in asm");
            assert!(asm.contains("v_mfma_f32_16x16x32_bf8_fp8"), "missing bf8_fp8 MFMA in asm");
            assert!(asm.contains("v_mfma_f32_16x16x32_bf8_bf8"), "missing bf8_bf8 MFMA in asm");
            assert!(!asm.contains("flat_load"), "unexpected flat_load in gfx942 tile asm");
            assert!(asm.contains("global_load_dwordx4"), "missing global_load_dwordx4 in asm");
            assert!(asm.contains("ds_swizzle_b32"), "missing ds_swizzle_b32 in asm");
            assert!(
                !asm.contains(".amdhsa_private_segment_fixed_size 4")
                    && asm
                        .lines()
                        .filter(|l| l.trim_start().starts_with(".amdhsa_private_segment_fixed_size"))
                        .all(|l| l.trim() == ".amdhsa_private_segment_fixed_size 0"),
                "tile module spilled to scratch:\n{}",
                asm.lines()
                    .filter(|l| l.contains("private_segment_fixed_size") || l.contains("accum_offset") || l.contains("next_free_vgpr"))
                    .collect::<Vec<_>>()
                    .join("\n")
            );
        }
    }
    let has_llvm = std::env::var("AMDA_DISABLE_EXTERNAL_LLVM").as_deref() != Ok("1")
        && tc.has_codegen_tools();
    let has_aot = amda_compiler::aot_bundle_summary().embedded_entries > 0
        && amda_compiler::aot_enabled();
    let res = compiler.compile_module_artifact(amda_compiler::TILE_GEMM_AOT_TAG, IsaTarget::Gfx942);
    if !has_llvm && !has_aot {
        assert!(res.is_err());
        return;
    }
    let art = res.expect("tile module compiles via embedded AOT or external LLVM");
    let image = amda_elf::parse_hsaco(&art.hsaco).expect("tile HSACO parses");
    assert_eq!(image.isa, IsaTarget::Gfx942);
    let names: Vec<&str> = image.kernels.iter().map(|k| k.name.as_str()).collect();
    assert!(names.contains(&amda_compiler::TILE_GEMM_F16), "kernels: {names:?}");
    assert!(names.contains(&amda_compiler::TILE_GEMM_F16_BATCHED_INDIRECT), "kernels: {names:?}");
    assert!(names.contains(&amda_compiler::TILE_GEMM_BF16_BATCHED_INDIRECT), "kernels: {names:?}");
    assert!(names.contains(&amda_compiler::TILE128_GEMM_F16), "kernels: {names:?}");
    assert!(names.contains(&amda_compiler::TILE_GEMV_TN_F16), "kernels: {names:?}");
    assert!(names.contains(&"amda_tile_gemm_lt_e4m3_e4m3"), "kernels: {names:?}");
    assert!(names.contains(&"amda_tile128_gemm_lt_e4m3_e4m3"), "kernels: {names:?}");
    for meta in &image.kernels {
        let expected_lds = if meta.name.starts_with("amda_asm_gemm_256x256_")
            || meta.name.starts_with("amda_asm_gemm_256x224_")
        {
            65_536
        } else if meta.name.starts_with("amda_asm_gemm_256x128_")
            || meta.name.starts_with("amda_asm_gemm_128x64_")
        {
            49_152
        } else if meta.name.starts_with("amda_asm_gemm_128x128_")
            || meta.name.starts_with("amda_asm_gemm_64x64_")
        {
            32_768
        } else if meta.name.starts_with("amda_tile256_") {
            amda_compiler::TILE256_GEMM_LDS_BYTES
        } else if meta.name.starts_with("amda_tile_skinny_128x64_")
            || meta.name.starts_with("amda_tile_persist_sk_128x64_")
        {
            amda_compiler::TILE_SKINNY_128X64_LDS_BYTES
        } else if meta.name.starts_with("amda_tile_skinny_64x64_") {
            amda_compiler::TILE_SKINNY_64X64_LDS_BYTES
        } else if meta.name == amda_compiler::TILE_Q4_0_F32_MFMA_GEMM {
            amda_compiler::TILE_Q4_0_MFMA_LDS_BYTES
        } else if meta.name == amda_compiler::TILE_Q4_0_128_MFMA_GEMM {
            amda_compiler::TILE_Q4_0_128_MFMA_LDS_BYTES
        } else if meta.name == amda_compiler::TILE_Q4_0_256_MFMA_GEMM {
            amda_compiler::TILE_Q4_0_256_MFMA_LDS_BYTES
        } else if meta.name.starts_with("amda_tile_splitk_reduce")
            || meta.name == amda_compiler::TILE_Q4_0_SPLITK_REDUCE
        {
            0
        } else if meta.name.starts_with("amda_tile_streamk_") {
            amda_compiler::TILE_STREAMK_GEMM_LDS_BYTES
        } else if meta.name.starts_with("amda_tile128_") {
            amda_compiler::TILE128_GEMM_LDS_BYTES
        } else if meta.name.starts_with("amda_tile_gemv_") {
            amda_compiler::TILE_GEMV_LDS_BYTES
        } else {
            amda_compiler::TILE_GEMM_LDS_BYTES
        };
        assert_eq!(
            meta.group_segment_fixed_size, expected_lds,
            "unexpected LDS bytes for {}",
            meta.name
        );
        assert_eq!(
            meta.private_segment_fixed_size, 0,
            "unexpected scratch spilling in {}",
            meta.name
        );
        let offsets: Vec<u32> = meta.args.iter().map(|a| a.offset).collect();
        if meta.name == amda_compiler::TILE_SPLITK_REDUCE_LT {
            assert!(meta.kernarg_segment_size >= 80);
            assert_eq!(
                offsets,
                vec![0, 8, 16, 24, 32, 40, 48, 52, 56, 60, 64, 68, 72, 76]
            );
        } else if meta.name == amda_compiler::TILE_Q4_0_F32_MFMA_GEMM
            || meta.name == amda_compiler::TILE_Q4_0_128_MFMA_GEMM
            || meta.name == amda_compiler::TILE_Q4_0_256_MFMA_GEMM
            || meta.name == amda_compiler::TILE_Q4_0_SPLITK_REDUCE
        {
            assert!(meta.kernarg_segment_size >= amda_compiler::TILE_Q4_0_MFMA_KERNARG_BYTES);
            assert_eq!(offsets, vec![0, 8, 16, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 72]);
        } else if meta.name == amda_compiler::TILE_SPLITK_REDUCE_FLAT {
            assert!(meta.kernarg_segment_size >= 56);
            assert_eq!(offsets, vec![0, 8, 16, 24, 32, 36, 40, 44, 48, 52]);
        } else if meta.name.starts_with("amda_asm_gemm_") {
            assert!(meta.kernarg_segment_size >= amda_compiler::AMDA_ASM_GEMM_KERNARG_BYTES);
            assert_eq!(
                offsets,
                vec![0, 8, 16, 24, 32, 40, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 96, 104, 112]
            );
        } else if meta.name == amda_compiler::TILE_SPLITK_REDUCE {
            assert!(meta.kernarg_segment_size >= 56);
            assert_eq!(offsets, vec![0, 8, 16, 20, 24, 28, 32, 40, 44, 48, 52]);
        } else if meta.name.starts_with("amda_tile_streamk_gemm_lt_")
            || meta.name.starts_with("amda_tile_persist_sk_128x64_gemm_lt_")
        {
            assert!(meta.kernarg_segment_size >= 148);
            assert_eq!(
                offsets,
                vec![
                    0, 8, 16, 24, 28, 32, 36, 40, 44, 48, 56, 64, 72, 76, 80, 84, 88, 96, 104,
                    112, 120, 128, 136, 144
                ]
            );
        } else if meta.name.starts_with("amda_tile_streamk_")
            || meta.name.starts_with("amda_tile_persist_sk_")
        {
            assert!(meta.kernarg_segment_size >= 116);
            assert_eq!(
                offsets,
                vec![0, 8, 16, 24, 28, 32, 36, 40, 44, 48, 56, 64, 72, 76, 80, 84, 88, 96, 104, 112]
            );
        } else if meta.name.contains("_gemm_lt_") {
            assert!(meta.kernarg_segment_size >= 124);
            assert_eq!(
                offsets,
                vec![
                    0, 8, 16, 24, 28, 32, 36, 40, 44, 48, 56, 64, 72, 76, 80, 84, 88, 96, 104,
                    112, 120
                ]
            );
        } else if meta.name.ends_with("_batched_indirect") {
            assert!(meta.kernarg_segment_size >= 68);
            assert_eq!(
                offsets,
                vec![0, 8, 16, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64]
            );
        } else {
            assert!(meta.kernarg_segment_size >= 92);
            assert_eq!(
                offsets,
                vec![0, 8, 16, 24, 28, 32, 36, 40, 44, 48, 56, 64, 72, 76, 80, 84, 88]
            );
        }
    }
    if let Some(asm) =
        amda_compiler::disassemble_hsaco_with_objdump(&art.hsaco, IsaTarget::Gfx942).expect("objdump")
    {
        assert!(asm.contains("v_mfma_f32_16x16x16"), "MFMA instructions must be present");
        assert!(
            asm.contains("global_load_dwordx4"),
            "vectorized 16B global_load_dwordx4 must be present:\n{asm}"
        );
        assert!(
            asm.contains("ds_swizzle_b32"),
            "Wave64 GEMV ds_swizzle_b32 reduction must be present:\n{asm}"
        );
    }
}

#[test]
fn m3b_perm_bfe_dpp_swizzle_and_maxntid_codegen() {
    let ptx = r#"
        .version 7.8
        .target sm_80
        .address_size 64

        .visible .entry quant_decode_ops(
            .param .u64 out_ptr,
            .param .u32 a_in,
            .param .u32 b_in
        )
        .maxntid 128, 1, 1
        {
            .reg .b32 %r<16>;
            .reg .b64 %rd<3>;

            ld.param.u64 %rd0, [out_ptr];
            ld.param.u32 %r0, [a_in];
            ld.param.u32 %r1, [b_in];

            prmt.b32 %r2, %r0, %r1, 0x5410;
            prmt.b32 %r3, %r2, %r1, 0x9B40;
            prmt.b32 %r4, %r2, %r1, 0x8A40;
            bfe.s32 %r5, %r3, 8, 8;
            bfi.b32 %r6, %r5, %r4, 8, 8;

            shfl.sync.bfly.b32 %r7, %r6, 16, 31, 0xffffffff;
            add.u32 %r6, %r6, %r7;
            shfl.sync.bfly.b32 %r7, %r6, 8, 31, 0xffffffff;
            add.u32 %r6, %r6, %r7;
            shfl.sync.bfly.b32 %r7, %r6, 4, 31, 0xffffffff;
            add.u32 %r6, %r6, %r7;
            shfl.sync.bfly.b32 %r7, %r6, 2, 31, 0xffffffff;
            add.u32 %r6, %r6, %r7;
            shfl.sync.bfly.b32 %r7, %r6, 1, 31, 0xffffffff;
            add.u32 %r6, %r6, %r7;
            shfl.sync.idx.b32 %r8, %r6, 0, 31, 0xffffffff;

            cvta.to.global.u64 %rd1, %rd0;
            st.global.u32 [%rd1], %r8;
            ret;
        }
    "#;

    let parsed = parse_ptx(ptx).expect("quant_decode_ops PTX parses");
    for target in [IsaTarget::Gfx942, IsaTarget::Gfx1100] {
        let ir = lower_ptx_to_ir(&parsed, target).expect("lowers");
        assert_eq!(ir.kernels[0].metadata.max_flat_workgroup_size, 128);
        let llvm_ir = amda_compiler::emit_llvm_ir(&ir, target);
        validate_llvm_ir(&llvm_ir).unwrap_or_else(|e| panic!("{target}: {e}\n{llvm_ir}"));
        assert!(llvm_ir.contains("\"amdgpu-flat-work-group-size\"=\"1,128\""));
        assert!(llvm_ir.contains("call i32 @llvm.amdgcn.perm("));
        assert!(llvm_ir.contains("call i32 @__amda_prmt_b32(")); // even-byte sign fill 0x8A40 falls back
        assert!(llvm_ir.contains("call i32 @llvm.amdgcn.update.dpp.i32("));
        assert!(llvm_ir.contains("call i32 @llvm.amdgcn.ds.swizzle("));
        assert!(!llvm_ir.contains("call i32 @llvm.amdgcn.ds.bpermute("));

        if LlvmToolchain::discover().has_codegen_tools() {
            let hsaco = compile_llvm_ir_to_hsaco(&llvm_ir, target).expect("llc/lld");
            if let Some(asm) =
                amda_compiler::disassemble_hsaco_with_objdump(&hsaco, target).expect("objdump")
            {
                assert!(asm.contains("v_perm_b32"), "missing v_perm_b32 on {target}:\n{asm}");
                assert!(asm.contains("quad_perm"), "missing DPP quad_perm on {target}:\n{asm}");
                assert!(asm.contains("row_ror:8"), "missing DPP row_ror:8 on {target}:\n{asm}");
                assert!(asm.contains("ds_swizzle_b32"), "missing ds_swizzle_b32 in {target}:\n{asm}");
            }
        }
    }
}

#[test]
fn m3b_flash_attention_module_compiles_with_zero_spilling() {
    let compiler = amda_compiler::Compiler::with_cache_dir(None);
    let art_1030 = compiler
        .compile_flash_attn_module(IsaTarget::Gfx1030)
        .expect("gfx1030 flash attn module compiles with amda_ggml_fattn_f16");
    let img_1030 = amda_elf::parse_hsaco(&art_1030.hsaco).expect("parse gfx1030 fa hsaco");
    assert_eq!(img_1030.isa, IsaTarget::Gfx1030);
    assert!(img_1030
        .kernels
        .iter()
        .any(|k| k.name == amda_compiler::GGML_FATTN_F16));
    for k in &img_1030.kernels {
        assert_eq!(
            k.private_segment_fixed_size, 0,
            "gfx1030 flash attn kernel {} spilled",
            k.name
        );
    }

    let tc = LlvmToolchain::discover();
    if std::env::var("AMDA_DISABLE_EXTERNAL_LLVM").as_deref() != Ok("1") {
        if let Some(llc) = &tc.llc {
            let ir = amda_compiler::emit_flash_attn_module_llvm_ir(IsaTarget::Gfx942)
                .expect("gfx942 flash attn llvm ir");
            let pid = std::process::id();
            let tmp_ll = std::env::temp_dir().join(format!("amda_flash_attn_verify_{pid}.ll"));
            let tmp_bc = std::env::temp_dir().join(format!("amda_flash_attn_verify_{pid}.bc"));
            std::fs::write(&tmp_ll, &ir).expect("write temp ll");
            let llc_in = if let Some(opt) = &tc.opt {
                let opt_out = std::process::Command::new(opt)
                    .args(["-O2"])
                    .arg(&tmp_ll)
                    .arg("-o")
                    .arg(&tmp_bc)
                    .output()
                    .expect("spawn opt");
                assert!(
                    opt_out.status.success(),
                    "opt rejected flash attention module:\n{}",
                    String::from_utf8_lossy(&opt_out.stderr)
                );
                &tmp_bc
            } else {
                &tmp_ll
            };
            let out = std::process::Command::new(llc)
                .args(["-march=amdgcn", "-mcpu=gfx942", "-O2", "-o", "-"])
                .arg(llc_in)
                .output()
                .expect("spawn llc");
            let _ = std::fs::remove_file(&tmp_ll);
            let _ = std::fs::remove_file(&tmp_bc);
            assert!(
                out.status.success(),
                "llc rejected flash attention module:\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
            let asm = String::from_utf8_lossy(&out.stdout);
            assert!(asm.contains("v_mfma_f32_16x16x16_f16") || asm.contains("v_mfma_f32_16x16x16f16"));
            assert!(
                asm.contains("v_mfma_f32_16x16x16_bf16")
                    || asm.contains("v_mfma_f32_16x16x16bf16")
                    || asm.contains("v_mfma_f32_32x32x8_bf16")
                    || asm.contains("v_mfma_f32_32x32x8bf16")
            );
            assert!(asm.contains("global_load_dwordx4"));
            assert!(asm.contains("ds_swizzle_b32"));
            assert!(asm.contains("ds_bpermute_b32"), "missing ds_bpermute_b32 in M8 FA2 asm");
            assert!(
                asm.lines()
                    .filter(|l| l.trim_start().starts_with(".amdhsa_private_segment_fixed_size"))
                    .all(|l| l.trim() == ".amdhsa_private_segment_fixed_size 0"),
                "flash attention spilled to scratch:\n{}",
                asm.lines()
                    .filter(|l| l.contains("private_segment_fixed_size") || l.contains("accum_offset") || l.contains("next_free_vgpr"))
                    .collect::<Vec<_>>()
                    .join("\n")
            );
            assert!(
                !asm.contains("flat_load"),
                "flash attention emitted unexpected flat_load:\n{asm}"
            );
        }
    }
    if std::env::var("AMDA_DISABLE_EXTERNAL_LLVM").as_deref() != Ok("1") && tc.has_codegen_tools() {
        let art = compiler
            .compile_module_artifact(b"; AMDA_FLASH_ATTN_MODULE v5\0", IsaTarget::Gfx942)
            .expect("flash attn hsaco");
        let image = amda_elf::parse_hsaco(&art.hsaco).expect("parse flash attn hsaco");
        assert_eq!(image.kernels.len(), 11);
        for meta in &image.kernels {
            assert_eq!(meta.private_segment_fixed_size, 0, "FA kernel {} spilled on gfx942", meta.name);
            let is_ggml_fattn = meta.name == amda_compiler::GGML_FATTN_MFMA_F16
                || meta.name == amda_compiler::GGML_FATTN_MFMA_F16_D256
                || meta.name == amda_compiler::GGML_FATTN_F16
                || meta.name == amda_compiler::GGML_FATTN_WMMA_F16
                || meta.name == amda_compiler::GGML_FATTN_WMMA_F16_D256;
            if is_ggml_fattn {
                assert!(
                    matches!(
                        meta.kernarg_segment_size,
                        amda_compiler::GGML_FATTN_KERNARG_BYTES
                            | amda_compiler::GGML_FATTN_LEGACY_KERNARG_BYTES
                    ),
                    "unexpected kernarg size {} for {}",
                    meta.kernarg_segment_size,
                    meta.name
                );
                continue;
            }
            let expected_ka = if meta.name == amda_compiler::FLASH_ATTN_PAGED_F16 {
                amda_compiler::FLASH_ATTN_PAGED_KERNARG_BYTES
            } else if meta.name == amda_compiler::FLASH_ATTN_MFMA_F16_SPLITKV
                || meta.name == amda_compiler::FLASH_ATTN_MFMA_BF16_SPLITKV
            {
                amda_compiler::FLASH_ATTN_SPLITKV_KERNARG_BYTES
            } else if meta.name == amda_compiler::FLASH_ATTN_SPLITKV_REDUCE {
                amda_compiler::FLASH_ATTN_SPLITKV_REDUCE_KERNARG_BYTES
            } else {
                amda_compiler::FLASH_ATTN_KERNARG_BYTES
            };
            assert_eq!(meta.kernarg_segment_size, expected_ka, "kernarg mismatch for {}", meta.name);
        }
    }
}

#[test]
fn m4_rdna3_strix_halo_and_rdna4_wmma_tile_and_flash_attn_compile_zero_spill() {
    let compiler = amda_compiler::Compiler::with_cache_dir(None);
    let tc = LlvmToolchain::discover();
    if std::env::var("AMDA_DISABLE_EXTERNAL_LLVM").as_deref() == Ok("1") || !tc.has_codegen_tools() {
        return;
    }

    for target in [
        IsaTarget::Gfx950,
        IsaTarget::Gfx1100,
        IsaTarget::Gfx1103,
        IsaTarget::Gfx1151,
        IsaTarget::Gfx1200,
        IsaTarget::Gfx1201,
    ] {
        // 1. Matrix-Core Tile GEMM + FP8 cublasLt + GEMV HSACO
        let tile_art = compiler
            .compile_tile_gemm_module(target)
            .unwrap_or_else(|e| panic!("tile module failed on {target}: {e}"));
        let tile_img = amda_elf::parse_hsaco(&tile_art.hsaco).expect("parse tile hsaco");
        assert_eq!(tile_img.isa, target);
        let expected_tile_kernels = if target == IsaTarget::Gfx950 && tc.has_asm_tools() {
            91
        } else if amda_compiler::tile_pingpong_supported(target) {
            67
        } else if target == IsaTarget::Gfx1201 {
            20
        } else {
            18
        };
        assert_eq!(tile_img.kernels.len(), expected_tile_kernels, "all F16/BF16/FP8/GEMV/M8 kernels must emit on {target}");
        for meta in &tile_img.kernels {
            assert_eq!(
                meta.private_segment_fixed_size, 0,
                "tile kernel {} spilled to scratch on {target}",
                meta.name
            );
            assert_eq!(meta.wavefront_size, target.native_wave_size());
        }
        if let Some(dis) = disassemble_hsaco_with_objdump(&tile_art.hsaco, target)
            .unwrap_or_else(|e| panic!("llvm-objdump tile failed on {target}: {e}"))
        {
            if target == IsaTarget::Gfx950 {
                assert!(dis.contains("v_mfma_f32_16x16x16"));
                assert!(
                    dis.contains("v_mfma_f32_16x16x32_fp8_fp8"),
                    "missing v_mfma_f32_16x16x32_fp8_fp8 on {target}"
                );
                if tc.has_asm_tools() {
                    assert!(
                        dis.contains("v_mfma_f32_16x16x32_f16"),
                        "missing v_mfma_f32_16x16x32_f16 on {target}"
                    );
                    assert!(
                        dis.contains("v_mfma_f32_32x32x16_f16"),
                        "missing v_mfma_f32_32x32x16_f16 on {target}"
                    );
                    assert!(
                        dis.contains("v_mfma_f32_16x16x128_f8f6f4"),
                        "missing v_mfma_f32_16x16x128_f8f6f4 on {target}"
                    );
                    assert!(
                        dis.contains("v_mfma_f32_32x32x64_f8f6f4"),
                        "missing v_mfma_f32_32x32x64_f8f6f4 on {target}"
                    );
                }
            } else {
                assert!(
                    dis.contains("v_wmma_f32_16x16x16_f16"),
                    "missing v_wmma_f32_16x16x16_f16 on {target}"
                );
                assert!(
                    dis.contains("v_wmma_f32_16x16x16_bf16"),
                    "missing v_wmma_f32_16x16x16_bf16 on {target}"
                );
                if target.is_gfx12_family() {
                    assert!(
                        dis.contains("v_wmma_f32_16x16x16_fp8_fp8"),
                        "missing v_wmma_f32_16x16x16_fp8_fp8 on {target}"
                    );
                }
            }
            assert!(
                !dis.contains("flat_load"),
                "unexpected flat_load in tile disassembly on {target}"
            );
        }

        // 2. Matrix-Core FlashAttention-2 Prefill + Split-KV Decode HSACO
        let fa_art = compiler
            .compile_flash_attn_module(target)
            .unwrap_or_else(|e| panic!("flash attn module failed on {target}: {e}"));
        let fa_img = amda_elf::parse_hsaco(&fa_art.hsaco).expect("parse flash attn hsaco");
        assert_eq!(fa_img.isa, target);
        let expected_fa_kernels: &[usize] = if target == IsaTarget::Gfx1201 {
            assert!(fa_img.kernels.iter().any(|k| k.name == "amda_flash_attn_decode_bf16"));
            &[4, 7]
        } else if target == IsaTarget::Gfx950 {
            &[10, 11]
        } else {
            &[2, 3, 5, 6]
        };
        assert!(
            expected_fa_kernels.contains(&fa_img.kernels.len()),
            "unexpected FA kernel count {} for {target}",
            fa_img.kernels.len()
        );
        for meta in &fa_img.kernels {
            assert_eq!(
                meta.private_segment_fixed_size, 0,
                "flash attn kernel {} spilled to scratch on {target}",
                meta.name
            );
            assert_eq!(meta.wavefront_size, target.native_wave_size());
        }
        if let Some(dis) = disassemble_hsaco_with_objdump(&fa_art.hsaco, target)
            .unwrap_or_else(|e| panic!("llvm-objdump flash attn failed on {target}: {e}"))
        {
            if target == IsaTarget::Gfx950 {
                assert!(dis.contains("v_mfma_f32_16x16x16"));
            } else {
                assert!(
                    dis.contains("v_wmma_f32_16x16x16_f16"),
                    "missing v_wmma_f32_16x16x16_f16 in flash attn on {target}"
                );
            }
        }
    }
}

#[test]
fn m4_multi_sku_elf_flags_and_tier0_bfi_verification() {
    let ptx = r#"
        .version 8.0
        .target sm_80
        .address_size 64
        .visible .entry bfi_multi_sku(
            .param .u64 out_ptr,
            .param .u32 dyn_pos,
            .param .u32 dyn_len
        ) {
            .reg .b32 %r<10>;
            .reg .b64 %rd<4>;
            ld.param.u64 %rd0, [out_ptr];
            ld.param.u32 %r0, [dyn_pos];
            ld.param.u32 %r1, [dyn_len];
            cvta.to.global.u64 %rd1, %rd0;
            mov.u32 %r2, 0xCAFE;
            mov.u32 %r3, 0x12345678;
            bfi.b32 %r4, %r2, %r3, 8, 12;
            bfi.b32 %r5, %r2, %r3, %r0, %r1;
            st.global.u32 [%rd1], %r4;
            st.global.u32 [%rd1+4], %r5;
            ret;
        }
    "#;
    let compiler = amda_compiler::Compiler::with_cache_dir(None);
    let tc = LlvmToolchain::discover();
    let targets = [
        IsaTarget::Gfx942,
        IsaTarget::Gfx950,
        IsaTarget::Gfx1100,
        IsaTarget::Gfx1101,
        IsaTarget::Gfx1102,
        IsaTarget::Gfx1103,
        IsaTarget::Gfx1150,
        IsaTarget::Gfx1151,
        IsaTarget::Gfx1200,
        IsaTarget::Gfx1201,
    ];
    for target in targets {
        let art0 = compiler
            .compile_ptx_with_policy(ptx, target, TierPolicy::ForceTier0)
            .unwrap_or_else(|e| panic!("Tier 0 BFI failed on {target}: {e}"));
        let parsed0 = amda_elf::parse_hsaco(&art0.hsaco)
            .unwrap_or_else(|e| panic!("parse_hsaco Tier 0 failed on {target}: {e}"));
        assert_eq!(parsed0.isa, target);
        if let Some(txt) = disassemble_hsaco_with_objdump(&art0.hsaco, target)
            .unwrap_or_else(|e| panic!("llvm-objdump Tier 0 failed on {target}: {e}"))
        {
            assert!(
                txt.contains("v_bfi_b32"),
                "expected v_bfi_b32 in Tier 0 disasm on {target}:\n{txt}"
            );
        }

        if std::env::var("AMDA_DISABLE_EXTERNAL_LLVM").as_deref() != Ok("1") && tc.has_codegen_tools() {
            let art1 = compiler
                .compile_ptx_with_policy(ptx, target, TierPolicy::ForceTier1)
                .unwrap_or_else(|e| panic!("Tier 1 BFI failed on {target}: {e}"));
            let parsed1 = amda_elf::parse_hsaco(&art1.hsaco)
                .unwrap_or_else(|e| panic!("parse_hsaco Tier 1 failed on {target}: {e}"));
            assert_eq!(parsed1.isa, target);
        }
    }
}

#[test]
fn m6_redux_sync_ds_swizzle_readonly_and_shared_warp_pack_compile_across_targets() {
    let ptx = r#"
        .version 8.0
        .target sm_80
        .address_size 64

        .visible .entry m6_wp_smem_redux(
            .param .u64 p_in_a,
            .param .u64 p_in_b,
            .param .u64 p_out
        )
        .maxntid 32, 1, 1
        {
            .shared .align 16 .b8 smem[128];
            .reg .b32 %r<16>;
            .reg .b64 %rd<10>;

            ld.param.u64 %rd0, [p_in_a];
            ld.param.u64 %rd1, [p_in_b];
            ld.param.u64 %rd2, [p_out];
            cvta.to.global.u64 %rd0, %rd0;
            cvta.to.global.u64 %rd1, %rd1;
            cvta.to.global.u64 %rd2, %rd2;

            mov.u32 %r0, %tid.x;
            mov.u32 %r1, %ctaid.x;
            shl.b32 %r2, %r1, 5;
            add.u32 %r3, %r2, %r0;
            mul.wide.u32 %rd3, %r3, 4;

            add.u64 %rd4, %rd0, %rd3;
            add.u64 %rd5, %rd1, %rd3;
            ld.global.s32 %r4, [%rd4];
            ld.global.s32 %r5, [%rd5];
            add.s32 %r6, %r4, %r5;

            mov.u32 %r7, smem;
            shl.b32 %r8, %r0, 2;
            add.u32 %r9, %r7, %r8;
            st.shared.s32 [%r9], %r6;
            bar.sync 0;
            ld.shared.s32 %r10, [%r9];

            redux.sync.add.s32 %r11, %r10, 0xffffffff;
            shfl.sync.down.b32 %r12, %r11, 16, 0x1f, 0xffffffff;
            add.s32 %r13, %r11, %r12;

            add.u64 %rd6, %rd2, %rd3;
            st.global.s32 [%rd6], %r13;
            ret;
        }
    "#;

    let parsed = parse_ptx(ptx).expect("m6 sm_80 redux PTX must parse");
    let ir = lower_ptx_to_ir(&parsed, IsaTarget::Gfx942).expect("m6 PTX must lower");
    assert!(
        amda_compiler::is_wave64_warp_pack_eligible(&ir.kernels[0], IsaTarget::Gfx942),
        "1-warp kernel with .maxntid 32 and <= 16 KiB shared memory must be Wave64 warp-pack eligible"
    );
    let ro = amda_compiler::detect_readonly_global_ptr_params(&ir.kernels[0]);
    assert_eq!(ro, vec![true, true, false]);

    let llvm_ir = amda_compiler::emit_llvm_ir(&ir, IsaTarget::Gfx942);
    validate_llvm_ir(&llvm_ir).expect("m6 warp-packed LLVM IR must validate");
    assert!(llvm_ir.contains("@m6_wp_smem_redux__amda_wp64("));
    assert!(llvm_ir.contains("[256 x i8]"), "2x128B sub-warp LDS partition expected");
    assert!(llvm_ir.contains("ptr addrspace(1) readonly %arg_p_in_a"));
    assert!(llvm_ir.contains("ptr addrspace(1) readonly %arg_p_in_b"));
    assert!(!llvm_ir.contains("ptr addrspace(1) readonly %arg_p_out"));
    assert!(llvm_ir.contains("@llvm.amdgcn.ds.swizzle("));

    let tc = LlvmToolchain::discover();
    if std::env::var("AMDA_DISABLE_EXTERNAL_LLVM").as_deref() != Ok("1") && tc.has_codegen_tools() {
        let hsaco = compile_llvm_ir_to_hsaco(&llvm_ir, IsaTarget::Gfx942)
            .expect("llc/ld.lld must compile m6 warp-packed shared-memory kernel on gfx942");
        let parsed_elf = amda_elf::parse_hsaco(&hsaco).expect("HSACO must parse");
        assert_eq!(parsed_elf.isa, IsaTarget::Gfx942);
    }
}

#[test]
fn m6_native_mmvq_and_qkv3_module_compiles_zero_spill_on_gfx942_and_gfx1100() {
    let compiler = amda_compiler::Compiler::with_cache_dir(None);
    for target in [IsaTarget::Gfx942, IsaTarget::Gfx1100] {
        let art = compiler
            .compile_q4_gemv_module(target)
            .unwrap_or_else(|e| panic!("compile_q4_gemv_module failed for {target}: {e}"));
        let parsed = amda_elf::parse_hsaco(&art.hsaco).expect("parse mmvq HSACO");
        assert_eq!(parsed.isa, target);
        assert!(
            matches!(
                parsed.kernels.len(),
                amda_compiler::Q4_GEMV_KERNEL_COUNT
                    | amda_compiler::Q4_GEMV_V35_KERNEL_COUNT
                    | amda_compiler::Q4_GEMV_V30_KERNEL_COUNT
            ),
            "unexpected Q4 GEMV kernel count {} for {target}",
            parsed.kernels.len()
        );
        for k in &parsed.kernels {
            assert_eq!(
                k.private_segment_fixed_size, 0,
                "kernel '{}' on {target} spilled to scratch ({} bytes)",
                k.name, k.private_segment_fixed_size
            );
            if target == IsaTarget::Gfx942 && k.name.contains("_w64_") {
                assert_eq!(
                    k.group_segment_fixed_size, 0,
                    "Wave64 w64 kernel '{}' on gfx942 must use 0B fixed LDS (dynamic LDS only when flags=1) for full 16-WG/CU occupancy",
                    k.name
                );
            }
            if target == IsaTarget::Gfx942 && k.name.contains("_w256_") {
                assert_eq!(
                    k.group_segment_fixed_size, 0,
                    "Wave64 w256 2-row/wave kernel '{}' on gfx942 must use 0B LDS & 0 barriers, got {}",
                    k.name,
                    k.group_segment_fixed_size
                );
            }
        }
        if target == IsaTarget::Gfx942 {
            if let Some(dis) = disassemble_hsaco_with_objdump(&art.hsaco, target).expect("objdump")
            {
                assert!(
                    !dis.contains("flat_load"),
                    "native mmvq module on gfx942 must never emit generic flat_load instructions"
                );
            }
        }
    }
}

#[test]
fn m7_native_mmq_module_compiles_zero_spill_on_gfx942_gfx1100_and_gfx1200() {
    let compiler = amda_compiler::Compiler::with_cache_dir(None);
    for target in [IsaTarget::Gfx942, IsaTarget::Gfx1100, IsaTarget::Gfx1200] {
        let art = compiler
            .compile_mmq_module(target)
            .unwrap_or_else(|e| panic!("compile_mmq_module failed for {target}: {e}"));
        let parsed = amda_elf::parse_hsaco(&art.hsaco).expect("parse mmq HSACO");
        assert_eq!(parsed.isa, target);
        assert!(
            matches!(
                parsed.kernels.len(),
                amda_compiler::MMQ_KERNEL_COUNT
                    | amda_compiler::MMQ_V13_KERNEL_COUNT
                    | amda_compiler::MMQ_V11_KERNEL_COUNT
                    | amda_compiler::MMQ_V10_KERNEL_COUNT
                    | amda_compiler::MMQ_V9_KERNEL_COUNT
                    | amda_compiler::MMQ_LEGACY_KERNEL_COUNT
            ),
            "unexpected MMQ kernel count {} for {target}",
            parsed.kernels.len()
        );
        for k in &parsed.kernels {
            assert_eq!(
                k.private_segment_fixed_size, 0,
                "MMQ kernel '{}' on {target} spilled to scratch ({} bytes)",
                k.name, k.private_segment_fixed_size
            );
        }
        if let Some(dis) = disassemble_hsaco_with_objdump(&art.hsaco, target).expect("objdump") {
            assert!(
                !dis.contains("flat_load"),
                "native mmq module on {target} must never emit flat_load"
            );
            if target == IsaTarget::Gfx942 {
                assert!(
                    dis.contains("v_mfma_i32_16x16x32_i8"),
                    "expected hardware v_mfma_i32_16x16x32_i8 on gfx942"
                );
            } else {
                assert!(
                    dis.contains("v_wmma_i32_16x16x16_iu8"),
                    "expected hardware v_wmma_i32_16x16x16_iu8 on {target}"
                );
            }
        }
    }
}

#[test]
fn m7_ptx_mma_sync_lowers_to_hardware_mfma_and_wmma() {
    if !LlvmToolchain::discover().has_codegen_tools()
        || std::env::var("AMDA_DISABLE_EXTERNAL_LLVM").as_deref() == Ok("1")
    {
        return;
    }
    let ptx = r#"
.version 8.0
.target sm_80
.address_size 64
.visible .entry mma_f16(.param .u64 out_ptr) {
    .reg .u64 %rd<2>;
    .reg .b32 %r<10>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd0, [out_ptr];
    mov.u32 %r0, 1;
    mov.u32 %r1, 2;
    mov.u32 %r2, 3;
    mov.u32 %r3, 4;
    mov.u32 %r4, 5;
    mov.u32 %r5, 6;
    mov.f32 %f0, 0.0;
    mov.f32 %f1, 0.0;
    mov.f32 %f2, 0.0;
    mov.f32 %f3, 0.0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f4,%f5,%f6,%f7}, {%r0,%r1,%r2,%r3}, {%r4,%r5}, {%f0,%f1,%f2,%f3};
    st.global.f32 [%rd0], %f4;
    ret;
}
.visible .entry mma_bf16(.param .u64 out_ptr) {
    .reg .u64 %rd<2>;
    .reg .b32 %r<10>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd0, [out_ptr];
    mov.u32 %r0, 16256;
    mov.u32 %r1, 16256;
    mov.u32 %r2, 16256;
    mov.u32 %r3, 16256;
    mov.u32 %r4, 16256;
    mov.u32 %r5, 16256;
    mov.f32 %f0, 0.0;
    mov.f32 %f1, 0.0;
    mov.f32 %f2, 0.0;
    mov.f32 %f3, 0.0;
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f4,%f5,%f6,%f7}, {%r0,%r1,%r2,%r3}, {%r4,%r5}, {%f0,%f1,%f2,%f3};
    st.global.f32 [%rd0], %f4;
    ret;
}
.visible .entry mma_s8(.param .u64 out_ptr) {
    .reg .u64 %rd<2>;
    .reg .b32 %r<16>;
    ld.param.u64 %rd0, [out_ptr];
    mov.u32 %r0, 1;
    mov.u32 %r1, 2;
    mov.u32 %r2, 3;
    mov.u32 %r3, 4;
    mov.u32 %r4, 5;
    mov.u32 %r5, 6;
    mov.u32 %r6, 0;
    mov.u32 %r7, 0;
    mov.u32 %r8, 0;
    mov.u32 %r9, 0;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r10,%r11,%r12,%r13}, {%r0,%r1,%r2,%r3}, {%r4,%r5}, {%r6,%r7,%r8,%r9};
    st.global.u32 [%rd0], %r10;
    ret;
}
"#;
    let compiler = amda_compiler::Compiler::with_cache_dir(None);
    for target in [IsaTarget::Gfx942, IsaTarget::Gfx1100, IsaTarget::Gfx1200] {
        let art = compiler
            .compile_ptx_with_policy(ptx, target, amda_compiler::TierPolicy::Auto)
            .unwrap_or_else(|e| panic!("compile mma.sync failed for {target}: {e}"));
        assert_eq!(art.tier, amda_compiler::CompileTier::Tier1Optimizing);
        let parsed = amda_elf::parse_hsaco(&art.hsaco).expect("parse mma HSACO");
        let base_count = parsed
            .kernels
            .iter()
            .filter(|k| !k.name.ends_with(amda_compiler::WARP_PACK64_SUFFIX))
            .count();
        assert_eq!(base_count, 3);
        for k in &parsed.kernels {
            assert_eq!(
                k.private_segment_fixed_size, 0,
                "mma.sync kernel '{}' on {target} spilled to scratch ({} bytes)",
                k.name, k.private_segment_fixed_size
            );
        }
        if let Some(dis) = disassemble_hsaco_with_objdump(&art.hsaco, target).expect("objdump") {
            if target == IsaTarget::Gfx942 {
                assert!(
                    dis.contains("v_mfma_f32_16x16x16_f16")
                        || dis.contains("v_mfma_f32_16x16x16f16"),
                    "expected v_mfma_f32_16x16x16f16 on gfx942:\n{dis}"
                );
                assert!(
                    dis.contains("v_mfma_f32_16x16x16_bf16")
                        || dis.contains("v_mfma_f32_16x16x16bf16"),
                    "expected v_mfma_f32_16x16x16bf16_1k on gfx942:\n{dis}"
                );
                assert!(
                    dis.contains("v_mfma_i32_16x16x32_i8"),
                    "expected v_mfma_i32_16x16x32_i8 on gfx942:\n{dis}"
                );
            } else {
                assert!(
                    dis.contains("v_wmma_f32_16x16x16_f16"),
                    "expected v_wmma_f32_16x16x16_f16 on {target}:\n{dis}"
                );
                assert!(
                    dis.contains("v_wmma_f32_16x16x16_bf16"),
                    "expected v_wmma_f32_16x16x16_bf16 on {target}:\n{dis}"
                );
                assert!(
                    dis.contains("v_wmma_i32_16x16x16_iu8"),
                    "expected v_wmma_i32_16x16x16_iu8 on {target}:\n{dis}"
                );
            }
        }
    }

    // Keep the packed case in a separate module so the F32-output test above
    // cannot satisfy its instruction check. C and D share both registers.
    let packed = r#"
.version 8.0
.target sm_80
.address_size 64
.visible .entry mma_packed(.param .u64 ptr) {
    .reg .u64 %rd;
    .reg .b32 %r<8>;
    ld.param.u64 %rd, [ptr];
    ld.global.b32 %r0, [%rd];
    ld.global.b32 %r1, [%rd+4];
    ld.global.b32 %r2, [%rd+8];
    ld.global.b32 %r3, [%rd+12];
    ld.global.b32 %r4, [%rd+16];
    ld.global.b32 %r5, [%rd+20];
    ld.global.b32 %r6, [%rd+24];
    ld.global.b32 %r7, [%rd+28];
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%r6,%r7}, {%r0,%r1,%r2,%r3}, {%r4,%r5}, {%r6,%r7};
    st.global.b32 [%rd], %r6;
    st.global.b32 [%rd+4], %r7;
    ret;
}
"#;
    for target in [IsaTarget::Gfx942, IsaTarget::Gfx1100, IsaTarget::Gfx1200, IsaTarget::Gfx1201] {
        let art = compiler
            .compile_ptx_with_policy(packed, target, amda_compiler::TierPolicy::Auto)
            .unwrap_or_else(|e| panic!("compile packed MMA failed for {target}: {e}"));
        assert_eq!(art.tier, amda_compiler::CompileTier::Tier1Optimizing);
        let parsed = amda_elf::parse_hsaco(&art.hsaco).expect("parse packed MMA HSACO");
        assert!(parsed.kernels.iter().any(|k| k.name == "mma_packed"));
        for k in &parsed.kernels {
            assert_eq!(k.private_segment_fixed_size, 0, "packed MMA spilled on {target}");
        }
        if let Some(dis) = disassemble_hsaco_with_objdump(&art.hsaco, target).expect("objdump") {
            let found = if target == IsaTarget::Gfx942 {
                dis.contains("v_mfma_f32_16x16x16_f16") || dis.contains("v_mfma_f32_16x16x16f16")
            } else {
                dis.contains("v_wmma_f32_16x16x16_f16")
            };
            assert!(found, "packed MMA did not use matrix instructions on {target}:\n{dis}");
        }
    }

    // Verify AMDA_DISABLE_HW_MMA_SYNC=1 cleanly bypasses IrOp::MmaSync
    std::env::set_var("AMDA_DISABLE_HW_MMA_SYNC", "1");
    let ptx_mod = amda_compiler::parse_ptx(ptx).unwrap();
    let ir_fb = amda_compiler::lower_ptx_to_ir(&ptx_mod, IsaTarget::Gfx942).unwrap();
    std::env::remove_var("AMDA_DISABLE_HW_MMA_SYNC");
    assert!(
        ir_fb.kernels.iter().all(|k| k
            .insts
            .iter()
            .all(|i| !matches!(i.op, amda_compiler::IrOp::MmaSync { .. }))),
        "AMDA_DISABLE_HW_MMA_SYNC=1 must lower via legalize_sm80 fallback"
    );
}

#[test]
fn m10b_aten_compute_120_and_triton_sm89_fp8_compile_and_reject_hopper() {
    let aten_ptx = r#"
.version 9.0
.target compute_120
.address_size 64

.visible .entry m10b_aten_sm120_ops(
    .param .u64 in_ptr,
    .param .u64 out_ptr,
    .param .u64 red_ptr
)
{
    .shared .align 4 .b32 s_acc;
    .reg .f32 %f<10>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<8>;

    ld.param.u64 %rd0, [in_ptr];
    ld.param.u64 %rd1, [out_ptr];
    ld.param.u64 %rd2, [red_ptr];
    cvta.to.global.u64 %rd3, %rd0;
    cvta.to.global.u64 %rd4, %rd1;
    cvta.to.global.u64 %rd5, %rd2;

    mov.u32 %r0, %tid.x;
    st.shared.u32 [s_acc], %r0;
    bar.sync 0;
    atom.shared.add.u32 %r1, [s_acc], 1;

    ld.global.nc.L1::evict_first.v4.b32 {%r2, %r3, %r4, %r5}, [%rd3];
    st.global.L2::128B.v4.b32 [%rd4], {%r2, %r3, %r4, %r5};

    mov.f32 %f0, 0f3f800000;
    mov.f32 %f1, 0f40000000;
    cvt.rn.bf16x2.f32 %r6, %f0, %f1;
    st.global.u32 [%rd4+16], %r6;

    shfl.sync.bfly.b32 %f2, %f0, 1, 31, 0xffffffff;
    red.relaxed.gpu.global.add.f32 [%rd5], %f2;
    ret;
}
"#;
    let parsed_aten = parse_ptx(aten_ptx).expect("parse ATen compute_120 PTX");
    let ir_aten = lower_ptx_to_ir(&parsed_aten, IsaTarget::Gfx942).expect("lower ATen compute_120");
    let llvm_aten = amda_compiler::emit_llvm_ir(&ir_aten, IsaTarget::Gfx942);
    validate_llvm_ir(&llvm_aten).expect("validate ATen compute_120 LLVM IR");
    assert!(
        llvm_aten.contains("__amda_wp64"),
        "expected 1-warp companion kernel emission for ATen kernel"
    );
    assert!(
        llvm_aten.contains("atomicrmw fadd ptr addrspace(1)"),
        "expected global float atomicrmw fadd in LLVM IR"
    );
    assert!(
        llvm_aten.contains("fptrunc float"),
        "expected bf16 fptrunc in LLVM IR"
    );

    let triton_fp8_ptx = r#"
.version 8.5
.target sm_89
.address_size 64

.visible .entry m10b_triton_sm89_fp8(
    .param .u64 out_ptr
)
{
    .reg .f32 %f<12>;
    .reg .b16 %h<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<4>;

    ld.param.u64 %rd0, [out_ptr];
    cvta.to.global.u64 %rd1, %rd0;

    mov.f32 %f0, 0f3f800000;
    mov.f32 %f1, 0f40000000;
    cvt.rn.satfinite.e4m3x2.f32 %h0, %f0, %f1;
    cvt.rn.satfinite.e5m2x2.f32 %h1, %f0, %f1;
    cvt.rn.f16x2.e4m3x2 %r14, %h0;
    st.global.u32 [%rd1+16], %r14;

    mov.u32 %r0, 100992003;
    mov.u32 %r1, 0;
    mov.u32 %r2, 0;
    mov.u32 %r3, 0;
    mov.u32 %r4, 100992003;
    mov.u32 %r5, 0;
    mov.f32 %f4, 0f00000000;
    mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000;
    mov.f32 %f7, 0f00000000;

    cp.async.commit_group;
    cp.async.wait_group 0;

    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%f8,%f9,%f10,%f11}, {%r0,%r1,%r2,%r3}, {%r4,%r5}, {%f4,%f5,%f6,%f7};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e5m2.f32 {%f8,%f9,%f10,%f11}, {%r0,%r1,%r2,%r3}, {%r4,%r5}, {%f8,%f9,%f10,%f11};
    mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e4m3.f32 {%f8,%f9,%f10,%f11}, {%r0,%r1,%r2,%r3}, {%r4,%r5}, {%f8,%f9,%f10,%f11};
    mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e5m2.f32 {%f8,%f9,%f10,%f11}, {%r0,%r1,%r2,%r3}, {%r4,%r5}, {%f8,%f9,%f10,%f11};

    st.global.f32 [%rd1], %f8;
    ret;
}
"#;
    let parsed_fp8 = parse_ptx(triton_fp8_ptx).expect("parse Triton sm_89 FP8 PTX");
    // FP8 m16n8k32 mma.sync is kept as a hardware MFMA only when external LLVM codegen exists.
    if std::env::var("AMDA_DISABLE_EXTERNAL_LLVM").as_deref() != Ok("1")
        && LlvmToolchain::discover().has_codegen_tools()
    {
        let llvm_fp8 = {
            let ir = amda_compiler::IrModule {
                target: IsaTarget::Gfx942,
                ..lower_ptx_to_ir(&parsed_fp8, IsaTarget::Gfx942).expect("lower Triton sm_89 FP8")
            };
            amda_compiler::emit_llvm_ir(&ir, IsaTarget::Gfx942)
        };
        validate_llvm_ir(&llvm_fp8).expect("validate Triton sm_89 FP8 LLVM IR");
        for pat in [
            "@__amda_f32_to_e4m3",
            "@__amda_f32_to_e5m2",
            "@__amda_e4m3_to_f16",
            "@__amda_fp8_sanitize_negzero_i64",
            "@llvm.amdgcn.mfma.f32.16x16x32.fp8.fp8",
            "@llvm.amdgcn.mfma.f32.16x16x32.fp8.bf8",
            "@llvm.amdgcn.mfma.f32.16x16x32.bf8.fp8",
            "@llvm.amdgcn.mfma.f32.16x16x32.bf8.bf8",
        ] {
            assert!(llvm_fp8.contains(pat), "missing {pat} in Triton sm_89 LLVM IR");
        }

        let compiler = Compiler::with_cache_dir(None);
        let art = compiler
            .compile_ptx_with_policy(triton_fp8_ptx, IsaTarget::Gfx942, TierPolicy::Auto)
            .expect("compile Triton sm_89 FP8 to gfx942 HSACO");
        assert_eq!(art.tier, CompileTier::Tier1Optimizing);
        let parsed_elf = amda_elf::parse_hsaco(&art.hsaco).expect("parse sm_89 HSACO");
        assert!(
            parsed_elf.kernels.iter().all(|k| k.private_segment_fixed_size == 0),
            "Triton sm_89 FP8 kernel spilled to scratch"
        );
        let art_aten = compiler
            .compile_ptx_with_policy(aten_ptx, IsaTarget::Gfx942, TierPolicy::Auto)
            .expect("compile ATen compute_120 to gfx942 HSACO");
        let _ = amda_elf::parse_hsaco(&art_aten.hsaco).expect("parse ATen HSACO");
    }

    let hopper_wgmma = r#"
.version 8.5
.target sm_90a
.address_size 64
.visible .entry bad_wgmma() {
    wgmma.fence.sync.aligned;
    ret;
}
"#;
    let parsed_wg = parse_ptx(hopper_wgmma).expect("parse wgmma PTX");
    let err_wg = lower_ptx_to_ir(&parsed_wg, IsaTarget::Gfx942).expect_err("wgmma must error");
    assert!(
        err_wg.to_string().contains("wgmma"),
        "expected wgmma error, got: {err_wg}"
    );

    let hopper_tma = r#"
.version 8.5
.target sm_90
.address_size 64
.visible .entry bad_tma(.param .u64 p) {
    .shared .align 16 .b8 smem[64];
    .reg .b64 %rd0;
    ld.param.u64 %rd0, [p];
    cp.async.bulk.tensor.2d.shared::cluster.global.tile::cta [smem], [%rd0], 0;
    ret;
}
"#;
    if let Ok(parsed_tma) = parse_ptx(hopper_tma) {
        let err_tma =
            lower_ptx_to_ir(&parsed_tma, IsaTarget::Gfx942).expect_err("cp.async.bulk must error");
        assert!(
            matches!(err_tma, amda_compiler::CompileError::LoweringError(_)),
            "expected LoweringError for cp.async.bulk, got: {err_tma}"
        );
    }
}

#[test]
fn m10_byte_array_param_byref_and_extern_shared_lds_lowering() {
    let fill_bool_ptx = r#"
.version 8.5
.target sm_89
.address_size 64
.visible .entry fill_bool(
    .param .u32 p0,
    .param .align 1 .b8 p1[1],
    .param .align 8 .b8 p2[8]
) {
    .reg .pred %p<2>;
    .reg .b16 %rs<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<6>;
    ld.param.u64 %rd2, [p2];
    ld.param.u32 %r1, [p0];
    ld.param.u8 %rs1, [p1];
    cvta.to.global.u64 %rd1, %rd2;
    mov.u32 %r2, %tid.x;
    setp.ge.s32 %p1, %r2, %r1;
    @%p1 bra $L_DONE;
    cvt.u64.u32 %rd3, %r2;
    add.s64 %rd4, %rd1, %rd3;
    st.global.u8 [%rd4], %rs1;
$L_DONE:
    ret;
}
"#;
    let parsed_fill = parse_ptx(fill_bool_ptx).expect("parse fill_bool PTX");
    let ir_fill = lower_ptx_to_ir(&parsed_fill, IsaTarget::Gfx942).expect("lower fill_bool");
    assert!(
        !ir_fill.kernels[0].params[2].is_global_ptr,
        "byte-array param .b8 p2[8] must remain byref rather than ptr addrspace(1)"
    );
    let llvm_fill = amda_compiler::emit_llvm_ir(&ir_fill, IsaTarget::Gfx942);
    assert!(
        llvm_fill.contains("ptr addrspace(4) byref([8 x i8]) align 8 %arg_p2"),
        "expected byref([8 x i8]) signature in LLVM IR:\n{llvm_fill}"
    );

    let ext_smem_ptx = r#"
.version 8.5
.target sm_89
.address_size 64
.extern .shared .align 8 .b8 smem[];
.visible .entry ext_reduce(.param .u64 out) {
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [out];
    mov.u32 %r1, %tid.x;
    shl.b32 %r2, %r1, 2;
    add.u32 %r3, %r2, smem;
    st.shared.u32 [%r3], %r1;
    bar.sync 0;
    ld.shared.u32 %r3, [smem+16];
    st.global.u32 [%rd1], %r3;
    ret;
}
"#;
    let parsed_ext = parse_ptx(ext_smem_ptx).expect("parse ext_reduce");
    let ir_ext = lower_ptx_to_ir(&parsed_ext, IsaTarget::Gfx942).expect("lower ext_reduce");
    assert_eq!(ir_ext.kernels[0].shared_bytes, 0);
    let llvm_ext = amda_compiler::emit_llvm_ir(&ir_ext, IsaTarget::Gfx942);
    assert!(
        llvm_ext.contains(
            "@__amda_lds_ext_reduce = external hidden addrspace(3) global [0 x i8], align 16"
        ),
        "expected unsized external hidden LDS symbol in LLVM IR:\n{llvm_ext}"
    );
    assert!(
        llvm_ext.contains("getelementptr i8, ptr addrspace(3) @__amda_lds_ext_reduce, i32"),
        "expected non-inbounds GEP addressing on external hidden LDS:\n{llvm_ext}"
    );
    assert!(
        !llvm_ext.contains("ptrtoint ptr addrspace(3) @__amda_lds_ext_reduce to i32"),
        "unexpected ptrtoint/inttoptr on external hidden LDS:\n{llvm_ext}"
    );
}

#[test]
fn m10_set_scalar_and_f16x2_lowering() {
    let set_ptx = r#"
.version 8.5
.target sm_89
.address_size 64
.visible .entry test_set_variants(
    .param .u64 out_u32,
    .param .u64 out_f32
) {
    .reg .b32 %r<8>;
    .reg .f32 %f<4>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [out_u32];
    ld.param.u64 %rd2, [out_f32];
    mov.b32 %r1, 0x3c000000; // {1.0h, 0.0h}
    mov.b32 %r2, 0x3c003c00; // {1.0h, 1.0h}
    set.le.u32.f16x2 %r3, %r1, %r2;
    mov.f32 %f1, 0f40000000;
    mov.f32 %f2, 0f3f800000;
    set.gt.u32.f32 %r4, %f1, %f2;
    and.b32 %r5, %r3, %r4;
    st.global.u32 [%rd1], %r5;
    set.lt.f32.f32 %f3, %f2, %f1;
    st.global.f32 [%rd2], %f3;
    createpolicy.fractional.L2::evict_last.b64 %rd2, 1.0;
    ld.global.L1::evict_last.L2::cache_hint.b32 { %r5 }, [ %rd1 + 0 ], %rd2;
    shf.l.wrap.b32 %r6, %r5, %r3, 2;
    shf.r.clamp.b32 %r7, %r6, %r5, 33;
    st.global.u32 [%rd1], %r7;
    ret;
}
"#;
    let parsed = parse_ptx(set_ptx).expect("parse set_variants PTX");
    let ir = lower_ptx_to_ir(&parsed, IsaTarget::Gfx942).expect("lower set_variants");
    let llvm = amda_compiler::emit_llvm_ir(&ir, IsaTarget::Gfx942);
    assert!(llvm.contains("fcmp"), "expected fcmp in LLVM IR:\n{llvm}");
    assert!(
        llvm.contains("select i1"),
        "expected select i1 in LLVM IR:\n{llvm}"
    );
    if LlvmToolchain::discover().has_codegen_tools() {
        let compiler = Compiler::with_cache_dir(None);
        let art = compiler
            .compile_ptx_with_policy(set_ptx, IsaTarget::Gfx942, TierPolicy::Auto)
            .expect("compile set_variants to gfx942 HSACO");
        let _ = amda_elf::parse_hsaco(&art.hsaco).expect("parse set_variants HSACO");
    }
}

#[test]
fn m10_ptx_ptr_align1_kernarg_abi_alignment() {
    let ptx = r#"
.version 8.8
.target sm_90
.address_size 64
.visible .entry align_test(
    .param .u64 .ptr .global .align 1 p0,
    .param .u32 p1,
    .param .u64 .ptr .global .align 1 p2,
    .param .u32 p3,
    .param .u64 .ptr .global .align 1 p4
) {
    .reg .u64 %rd<4>;
    .reg .u32 %r<4>;
    ld.param.u64 %rd1, [p0];
    ld.param.u32 %r1, [p1];
    ld.param.u64 %rd2, [p2];
    ld.param.u32 %r2, [p3];
    ld.param.u64 %rd3, [p4];
    add.u32 %r3, %r1, %r2;
    st.global.u32 [%rd1], %r3;
    st.global.u32 [%rd2], %r1;
    st.global.u32 [%rd3], %r2;
    ret;
}
"#;
    let parsed = parse_ptx(ptx).expect("parse align_test");
    let ir = lower_ptx_to_ir(&parsed, IsaTarget::Gfx942).expect("lower align_test");
    let offsets: Vec<u32> = ir.kernels[0].metadata.args.iter().map(|a| a.offset).collect();
    assert_eq!(offsets, vec![0, 8, 16, 24, 32]);
    assert_eq!(ir.kernels[0].metadata.kernarg_segment_size, 40);
}

#[test]
fn m10_relaxed_acquire_release_vector_volatile_lowering() {
    let ptx = r#"
.version 8.8
.target sm_90
.address_size 64
.visible .entry mem_order_test(
    .param .u64 .ptr .global .align 16 state_ptr,
    .param .u64 .ptr .global .align 4 flag_ptr
) {
    .reg .pred %p<2>;
    .reg .u32 %r<4>;
    .reg .u64 %rd<6>;
    ld.param.u64 %rd1, [state_ptr];
    ld.param.u64 %rd2, [flag_ptr];
    mov.u64 %rd3, 100;
    mov.u64 %rd4, 42;
    st.relaxed.gpu.v2.u64 [%rd1], {%rd3, %rd4};
    mov.u32 %r1, 1;
    st.release.gpu.u32 [%rd2], %r1;
$L_spin:
    ld.relaxed.gpu.v2.u64 {%rd3, %rd4}, [%rd1];
    setp.eq.u64 %p0, %rd3, 99;
    @%p0 bra $L_spin;
    ld.acquire.gpu.u32 %r2, [%rd2];
    setp.ne.u32 %p1, %r2, 0;
    @%p1 ld.relaxed.gpu.u32 %r3, [%rd2];
    ret;
}
"#;
    let parsed = parse_ptx(ptx).expect("parse mem_order_test");
    let ir = lower_ptx_to_ir(&parsed, IsaTarget::Gfx942).expect("lower mem_order_test");
    let rt = amda_compiler::ir::IrModule::from_bytes(&ir.to_bytes()).expect("IR roundtrip");
    let llvm = amda_compiler::emit_llvm_ir(&rt, IsaTarget::Gfx942);
    assert!(
        llvm.contains("store volatile <2 x i64>"),
        "expected store volatile <2 x i64> in LLVM IR:\n{llvm}"
    );
    assert!(
        llvm.contains("load volatile <2 x i64>"),
        "expected load volatile <2 x i64> in LLVM IR:\n{llvm}"
    );
    assert!(
        llvm.contains("load volatile i32"),
        "expected load volatile i32 in LLVM IR:\n{llvm}"
    );
    assert!(
        llvm.contains("store volatile i32"),
        "expected store volatile i32 in LLVM IR:\n{llvm}"
    );
    assert!(
        llvm.contains("fence syncscope(\"agent\") seq_cst"),
        "expected agent fence in LLVM IR:\n{llvm}"
    );
    if LlvmToolchain::discover().has_codegen_tools() {
        let compiler = Compiler::with_cache_dir(None);
        let art = compiler
            .compile_ptx_with_policy(ptx, IsaTarget::Gfx942, TierPolicy::Auto)
            .expect("compile mem_order_test to gfx942 HSACO");
        let _ = amda_elf::parse_hsaco(&art.hsaco).expect("parse mem_order_test HSACO");
    }
}

#[test]
fn m10_barrier_emits_workgroup_fences_and_warp_sync_avoids_cta_barrier() {
    let cta_bar_ptx = r#"
.version 8.8
.target sm_90
.address_size 64
.visible .entry cta_bar_test(.param .u64 out_ptr) {
    .shared .align 4 .b32 smem[64];
    .reg .u32 %r<4>;
    .reg .u64 %rd<2>;
    ld.param.u64 %rd1, [out_ptr];
    mov.u32 %r1, %tid.x;
    st.shared.u32 [smem], %r1;
    bar.sync 0;
    ld.shared.u32 %r2, [smem];
    st.global.u32 [%rd1], %r2;
    ret;
}
"#;
    let parsed_cta = parse_ptx(cta_bar_ptx).expect("parse cta_bar_test");
    let ir_cta = lower_ptx_to_ir(&parsed_cta, IsaTarget::Gfx942).expect("lower cta_bar_test");
    let llvm_cta = amda_compiler::emit_llvm_ir(&ir_cta, IsaTarget::Gfx942);
    // LDS-only barrier (no global load) uses singlethread fences around s.barrier().
    assert!(
        llvm_cta.contains("fence syncscope(\"singlethread\") seq_cst"),
        "expected singlethread fence for LDS-only barrier:\n{llvm_cta}"
    );
    assert!(
        llvm_cta.contains("call void @llvm.amdgcn.s.barrier()"),
        "expected s.barrier() in cta_bar_test:\n{llvm_cta}"
    );
    assert!(
        !llvm_cta.contains("fence syncscope(\"workgroup\") release"),
        "LDS-only barrier must not emit workgroup release fence:\n{llvm_cta}"
    );

    let warp_bar_ptx = r#"
.version 8.8
.target sm_90
.address_size 64
.visible .entry warp_bar_test(.param .u64 out_ptr) {
    .shared .align 4 .b32 smem[64];
    .reg .u32 %r<4>;
    .reg .u64 %rd<2>;
    ld.param.u64 %rd1, [out_ptr];
    mov.u32 %r1, %tid.x;
    st.shared.u32 [smem], %r1;
    bar.warp.sync -1;
    ld.shared.u32 %r2, [smem];
    st.global.u32 [%rd1], %r2;
    ret;
}
"#;
    let parsed_warp = parse_ptx(warp_bar_ptx).expect("parse warp_bar_test");
    let ir_warp = lower_ptx_to_ir(&parsed_warp, IsaTarget::Gfx942).expect("lower warp_bar_test");
    let llvm_warp = amda_compiler::emit_llvm_ir(&ir_warp, IsaTarget::Gfx942);
    assert!(
        llvm_warp.contains("fence syncscope(\"singlethread\") seq_cst"),
        "expected singlethread fence for bar.warp.sync:\n{llvm_warp}"
    );
    assert!(
        !llvm_warp.contains("fence syncscope(\"agent\") seq_cst"),
        "bar.warp.sync must not emit agent seq_cst fence:\n{llvm_warp}"
    );
    assert!(
        !llvm_warp.contains("call void @llvm.amdgcn.s.barrier()"),
        "bar.warp.sync must not emit full-CTA s.barrier():\n{llvm_warp}"
    );
}

#[test]
fn tier0_disassembly_roundtrip_all_targets() {
    let _env_lock = amda_compiler::llvm_toolchain::read_external_llvm_env_lock();
    let has_objdump = LlvmToolchain::discover().objdump.is_some();
    let compiler = Compiler::with_cache_dir(None);
    let targets = [
        IsaTarget::Gfx942,
        IsaTarget::Gfx1030,
        IsaTarget::Gfx1100,
        IsaTarget::Gfx1151,
        IsaTarget::Gfx1200,
        IsaTarget::Gfx1201,
    ];

    for target in targets {
        for (name, ptx_src) in [
            ("vector_add", VECTOR_ADD_PTX),
            ("shared_reduce", SHARED_REDUCE_PTX),
        ] {
            let art = compiler
                .compile_ptx_with_policy(ptx_src, target, TierPolicy::ForceTier0)
                .unwrap_or_else(|e| panic!("Tier 0 compile failed for {name} on {target}: {e}"));
            assert_eq!(art.tier, CompileTier::Tier0Fast);

            let parsed = amda_elf::parse_hsaco(&art.hsaco)
                .unwrap_or_else(|e| panic!("HSACO parse failed for {name} on {target}: {e}"));
            assert_eq!(parsed.isa, target);
            let text_sec = parsed
                .sections
                .iter()
                .find(|s| s.name == ".text")
                .expect("Tier 0 HSACO must contain .text");
            verify_encoded_machine_code(&text_sec.data, target).unwrap_or_else(|e| {
                panic!("verify_encoded_machine_code failed for {name} on {target}: {e}")
            });

            if !has_objdump {
                continue;
            }
            let disasm = disassemble_hsaco_with_objdump(&art.hsaco, target)
                .unwrap_or_else(|e| panic!("llvm-objdump failed for {name} on {target}: {e}"))
                .expect("llvm-objdump must return Some(disasm) when installed");
            assert!(
                disasm.contains("Disassembly of section .text:") && disasm.contains("s_endpgm"),
                "unexpected disassembly header/footer for {name} on {target}:\n{disasm}"
            );

            match (name, target) {
                ("vector_add", IsaTarget::Gfx1030) => {
                    for mnem in [
                        "s_load_dwordx2",
                        "v_cmp_ge_i32",
                        "s_cbranch_execz",
                        "v_add_co_u32",
                        "v_add_co_ci_u32",
                        "global_load_dword",
                        "global_store_dword",
                        "v_add_f32",
                    ] {
                        assert!(
                            disasm.contains(mnem),
                            "missing '{mnem}' in vector_add gfx1030 disassembly:\n{disasm}"
                        );
                    }
                }
                ("vector_add", IsaTarget::Gfx942) => {
                    for mnem in [
                        "s_load_dwordx2",
                        "v_cmp_ge_i32",
                        "s_cbranch_execz",
                        "v_add_co_u32",
                        "v_addc_co_u32",
                        "global_load_dword",
                        "global_store_dword",
                        "v_add_f32",
                    ] {
                        assert!(
                            disasm.contains(mnem),
                            "missing '{mnem}' in vector_add gfx942 disassembly:\n{disasm}"
                        );
                    }
                }
                ("vector_add", _) => {
                    assert!(disasm.contains("v_cmp_ge_i32"));
                    assert!(disasm.contains("v_add_f32"));
                }
                ("shared_reduce", IsaTarget::Gfx1030 | IsaTarget::Gfx942) => {
                    for mnem in [
                        "ds_write_b32",
                        "ds_read_b32",
                        "s_barrier",
                        "global_load_dword",
                        "global_store_dword",
                    ] {
                        assert!(
                            disasm.contains(mnem),
                            "missing '{mnem}' in shared_reduce {target} disassembly:\n{disasm}"
                        );
                    }
                }
                ("shared_reduce", _) => {
                    assert!(
                        disasm.contains("ds_store_b32") || disasm.contains("ds_write_b32"),
                        "missing DS store mnemonic in shared_reduce {target} disassembly:\n{disasm}"
                    );
                    assert!(
                        disasm.contains("ds_load_b32") || disasm.contains("ds_read_b32"),
                        "missing DS load mnemonic in shared_reduce {target} disassembly:\n{disasm}"
                    );
                }
                _ => unreachable!(),
            }
        }
    }
}
