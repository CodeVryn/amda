//! AMDA core AMD-native GPU runtime.

pub mod context;
pub mod diff;
pub mod error;
pub mod graph;
pub mod ipc;
pub(crate) mod launch;
pub mod memory;
pub mod module;
pub mod prefill;
pub mod profile;
pub mod stream;
pub mod trace;

pub use context::{Context, Runtime, TierStats};
pub use diff::{
    compare_f32_slices, execute_ptx_f32_on_backend, run_differential_ptx_f32, DiffKernelArg,
    DiffMismatch, DiffReport, DiffTolerance,
};
pub use error::RuntimeError;
pub use graph::{ExecutableGraph, ExecutionGraph, GraphNode, GraphNodeKind};
pub use ipc::{
    close_ipc_mem_handle, export_ipc_mem_handle, open_ipc_mem_handle, AmdaIpcEventWireHandle,
    AmdaIpcMemWireHandle, IPC_HANDLE_BYTES,
};
pub use memory::{
    align_up_alias, plan_activation_aliasing, ActivationAliasPlan, AliasStats,
    AliasedBufferPlacement, LivenessInterval, MemoryPool, MemoryStats, TransientAlloc,
    VmmAccessProt, VmmMapping, VmmPhysicalHandle, VmmRegistry, VmmReservation, ALIAS_ALIGNMENT,
    VMM_GRANULARITY,
};
pub use module::{pack_kernargs, KernelFunction, LoadedModule};
pub use profile::{
    gpu_profile_enabled, gpu_profile_snapshot, parse_profile_every, parse_profile_flag,
    record_kernel_profile_sample, GpuProfilerState, KernelProfileStats, ProfileKey, ProfileRow,
    PROFILE_RING_CAP, PROFILE_TOP_N,
};
pub use stream::{
    Event, Stream, CU_EVENT_BLOCKING_SYNC, CU_EVENT_DEFAULT, CU_EVENT_DISABLE_TIMING,
    CU_EVENT_INTERPROCESS,
};
pub use trace::{
    export_chrome_trace_json, format_hex_preview, load_profile_events_jsonl, parse_trace_flag,
    profile_enabled, profile_now_us, record_profile_event, trace_enabled, trace_log, ProfileEvent,
};

#[cfg(test)]
mod tests {
    use super::*;
    use amda_elf::IsaTarget;
    use amda_hal::MockBackend;
    use std::sync::Arc;

    const VEC_ADD_PTX: &str = r#"
        .version 7.8
        .target sm_80
        .address_size 64
        .visible .entry vector_add(
            .param .u64 a,
            .param .u64 b,
            .param .u64 c,
            .param .u32 n
        ) {
            .reg .pred %p<2>;
            .reg .f32 %f<4>;
            .reg .b32 %r<6>;
            .reg .b64 %rd<10>;

            ld.param.u64 %rd1, [a];
            ld.param.u64 %rd2, [b];
            ld.param.u64 %rd3, [c];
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

    #[test]
    fn mock_runtime_interprets_kernel_when_native_register_allocation_fails() {
        use amda_compiler::{llvm_toolchain::DisableExternalLlvmGuard, TierPolicy};
        use std::fmt::Write as _;

        let _llvm_guard = DisableExternalLlvmGuard::new();
        let live_registers = 48u64;
        let mut ptx = format!(
            r#"
                .version 7.8
                .target sm_80
                .address_size 64
                .visible .entry mock_register_pressure(.param .u64 out_ptr) {{
                    .reg .b64 %values<{live_registers}>;
                    .reg .b64 %out;
                    .reg .b64 %sum;
                    ld.param.u64 %out, [out_ptr];
                    cvta.to.global.u64 %out, %out;
            "#
        );
        // All 48 uniform 64-bit values are live together, exceeding Tier 0's physical SGPR pool.
        for i in 0..live_registers {
            writeln!(ptx, "mov.u64 %values{i}, {};", i + 1).unwrap();
        }
        ptx.push_str("mov.u64 %sum, 0;\n");
        for i in 0..live_registers {
            writeln!(ptx, "add.u64 %sum, %sum, %values{i};").unwrap();
        }
        ptx.push_str("st.global.u64 [%out], %sum;\nret;\n}\n");

        let target = IsaTarget::Gfx1100;
        let runtime = Runtime::with_backend(Arc::new(MockBackend::with_device_count(2, target)));
        runtime
            .compiler()
            .compile_ptx_with_policy(&ptx, target, TierPolicy::ForceTier0)
            .expect_err("native register allocation must fail");
        let artifact = runtime
            .compiler()
            .compile_ptx_with_policy(&ptx, target, TierPolicy::ForceTier1)
            .expect("the mock runtime must support IR-only compilation");
        let image = amda_elf::parse_hsaco(&artifact.hsaco).unwrap();
        assert!(!image.has_machine_code());

        let ctx = runtime.create_context(1).unwrap();
        let module = ctx.load_module(&artifact.hsaco).unwrap();
        let func = module.get_function("mock_register_pressure").unwrap();
        let out = ctx.alloc(8).unwrap();
        ctx.copy_htod(out, &0u64.to_le_bytes()).unwrap();
        ctx.launch_kernel(&func, [1, 1, 1], [1, 1, 1], 0, None, &[&out.to_le_bytes()])
            .unwrap();
        ctx.synchronize().unwrap();

        let mut result = [0u8; 8];
        ctx.copy_dtoh(&mut result, out).unwrap();
        let expected: u64 = (1..=live_registers).sum();
        assert_eq!(u64::from_le_bytes(result), expected);

        ctx.free(out).unwrap();
        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn slab_pool_reuses_buffers_and_launches_kernel() {
        let rt = Runtime::with_backend(Arc::new(MockBackend::with_isa(IsaTarget::Gfx1100)));
        let ctx = rt.create_context(0).unwrap();

        let p1 = ctx.alloc(1024).unwrap();
        ctx.free(p1).unwrap();
        let p2 = ctx.alloc(1024).unwrap();
        assert_eq!(p1, p2);
        assert_eq!(ctx.memory_stats().pool_hits, 1);
        ctx.free(p2).unwrap();

        let module = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let func = module.get_function("vector_add").unwrap();

        let n = 300u32;
        let bytes = (n as usize) * 4;
        let da = ctx.alloc(bytes).unwrap();
        let db = ctx.alloc(bytes).unwrap();
        let dc = ctx.alloc(bytes).unwrap();

        let ha: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let hb: Vec<f32> = (0..n).map(|i| (i * 2) as f32).collect();
        let ha_bytes: Vec<u8> = ha.iter().flat_map(|f| f.to_le_bytes()).collect();
        let hb_bytes: Vec<u8> = hb.iter().flat_map(|f| f.to_le_bytes()).collect();

        ctx.copy_htod(da, &ha_bytes).unwrap();
        ctx.copy_htod(db, &hb_bytes).unwrap();

        let arg_a = da.to_le_bytes();
        let arg_b = db.to_le_bytes();
        let arg_c = dc.to_le_bytes();
        let arg_n = n.to_le_bytes();

        // 3 blocks x 128 threads = 384 threads (> 300, testing bounds check + multi-block HSA conversion)
        ctx.launch_kernel(
            &func,
            [3, 1, 1],
            [128, 1, 1],
            0,
            None,
            &[&arg_a, &arg_b, &arg_c, &arg_n],
        )
        .unwrap();

        let mut hc_bytes = vec![0u8; bytes];
        ctx.copy_dtoh(&mut hc_bytes, dc).unwrap();
        for (i, chunk) in hc_bytes.chunks_exact(4).enumerate() {
            let val = f32::from_le_bytes(chunk.try_into().unwrap());
            assert_eq!(val, (i * 3) as f32);
        }

        // Test graph capture & replay
        let kernarg_bytes =
            pack_kernargs(&func.metadata, &[&arg_a, &arg_b, &arg_c, &arg_n]).unwrap();
        let mut graph = ExecutionGraph::new();
        let n0 = graph
            .add_kernel_node(&func, [3, 1, 1], [128, 1, 1], 0, kernarg_bytes, &[])
            .unwrap();
        graph.add_barrier_node(&[n0]).unwrap();
        let exec = ctx.instantiate_graph(&graph).unwrap();
        ctx.launch_graph(&exec, None).unwrap();
        ctx.synchronize().unwrap();

        ctx.free(da).unwrap();
        ctx.free(db).unwrap();
        ctx.free(dc).unwrap();
        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn async_eager_launches_mark_dirty_and_compute_dtod_copies_exactly() {
        let rt = Runtime::with_backend(Arc::new(MockBackend::with_isa(IsaTarget::Gfx942)));
        let ctx = rt.create_context(0).unwrap();
        ctx.set_sync_launch(false);
        let module = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let func = module.get_function("vector_add").unwrap();

        let n = 64u32;
        let bytes = (n as usize) * 4;
        let da = ctx.alloc(bytes).unwrap();
        let db = ctx.alloc(bytes).unwrap();
        let dc = ctx.alloc(bytes).unwrap();
        let ones: Vec<u8> = (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect();
        ctx.copy_htod(da, &ones).unwrap();
        ctx.copy_htod(db, &ones).unwrap();
        ctx.copy_htod(dc, &vec![0u8; bytes]).unwrap();

        let arg_a = da.to_le_bytes();
        let arg_c = dc.to_le_bytes();
        let arg_n = n.to_le_bytes();
        // Accumulate c = c + 1 repeatedly (a = c, b = ones): every launch depends on the previous
        // one, so in-order async dispatch must preserve stream ordering through the kernarg ring.
        let launches = 300u32;
        for _ in 0..launches {
            ctx.launch_kernel(
                &func,
                [1, 1, 1],
                [64, 1, 1],
                0,
                None,
                &[&arg_c, &db.to_le_bytes(), &arg_c, &arg_n],
            )
            .unwrap();
        }
        assert_eq!(ctx.dirty_queue_count(), 1);
        let mut out = vec![0u8; bytes];
        ctx.copy_dtoh(&mut out, dc).unwrap();
        assert_eq!(ctx.dirty_queue_count(), 0);
        for chunk in out.chunks_exact(4) {
            assert_eq!(f32::from_le_bytes(chunk.try_into().unwrap()), launches as f32);
        }
        let _ = arg_a;

        // Compute-kernel DtoD (forced on the mock backend) including a non-multiple-of-16 tail.
        let len = 4096 + 7;
        let src = ctx.alloc(len).unwrap();
        let dst = ctx.alloc(len).unwrap();
        let pattern: Vec<u8> = (0..len).map(|i| (i * 31 % 251) as u8).collect();
        ctx.copy_htod(src, &pattern).unwrap();
        ctx.copy_htod(dst, &vec![0u8; len]).unwrap();
        ctx.copy_dtod_compute(dst, src, len, None).unwrap();
        let mut back = vec![0u8; len];
        ctx.copy_dtoh(&mut back, dst).unwrap();
        assert_eq!(back, pattern);
        assert!(ctx.copy_dtod_compute(dst + 4, src, 64, None).is_err());

        for p in [da, db, dc, src, dst] {
            ctx.free(p).unwrap();
        }
        ctx.unload_module(module).unwrap();
    }

    /// One-warp 16x8x16 Tensor-Core tile: `cp.async` staging, `ldmatrix` fragments (B either
    /// column-major with plain `ldmatrix` or row-major with `.trans`), and `mma.sync`.
    fn sm80_mma_tile_ptx(b_row_major: bool, bf16: bool) -> String {
        let ty = if bf16 { "bf16" } else { "f16" };
        let (b_addr, ldm_b) = if b_row_major {
            // Row-major B (16 k x 8 n): matrix j covers k rows 8j..8j+7; lane supplies row (k) addr.
            (
                "shl.b32 %r30, %r10, 3;\n            add.u32 %r30, %r30, %r8;\n            shl.b32 %r30, %r30, 4;\n            add.u32 %r31, %r5, %r30;",
                "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%r24, %r25}, [%r31];",
            )
        } else {
            // Column-major B: matrix j covers k 8j..8j+7 of column n = lane & 7.
            (
                "shl.b32 %r30, %r8, 5;\n            shl.b32 %r32, %r10, 4;\n            add.u32 %r30, %r30, %r32;\n            add.u32 %r31, %r5, %r30;",
                "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r24, %r25}, [%r31];",
            )
        };
        format!(
            r#"
        .version 7.8
        .target sm_80
        .address_size 64
        .visible .entry mma_tile(.param .u64 pa, .param .u64 pb, .param .u64 pd)
        {{
            .shared .align 16 .b8 sa[512];
            .shared .align 16 .b8 sb[256];
            .reg .pred %p<2>;
            .reg .f32 %f<8>;
            .reg .b32 %r<40>;
            .reg .b64 %rd<12>;
            ld.param.u64 %rd1, [pa];
            ld.param.u64 %rd2, [pb];
            ld.param.u64 %rd3, [pd];
            cvta.to.global.u64 %rd1, %rd1;
            cvta.to.global.u64 %rd2, %rd2;
            cvta.to.global.u64 %rd3, %rd3;
            mov.u32 %r1, %tid.x;
            mul.wide.u32 %rd4, %r1, 16;
            add.u64 %rd5, %rd1, %rd4;
            mov.u32 %r2, sa;
            shl.b32 %r3, %r1, 4;
            add.u32 %r4, %r2, %r3;
            cp.async.cg.shared.global [%r4], [%rd5], 16;
            mul.wide.u32 %rd6, %r1, 8;
            add.u64 %rd7, %rd2, %rd6;
            mov.u32 %r5, sb;
            shl.b32 %r6, %r1, 3;
            add.u32 %r7, %r5, %r6;
            cp.async.ca.shared.global [%r7], [%rd7], 8;
            cp.async.commit_group;
            cp.async.wait_all;
            bar.sync 0;
            and.b32 %r8, %r1, 7;
            shr.u32 %r9, %r1, 3;
            and.b32 %r10, %r9, 1;
            shr.u32 %r11, %r9, 1;
            and.b32 %r11, %r11, 1;
            shl.b32 %r12, %r10, 3;
            add.u32 %r12, %r12, %r8;
            shl.b32 %r12, %r12, 5;
            shl.b32 %r13, %r11, 4;
            add.u32 %r12, %r12, %r13;
            add.u32 %r14, %r2, %r12;
            ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r20, %r21, %r22, %r23}}, [%r14];
            {b_addr}
            {ldm_b}
            mov.f32 %f0, 0f3F800000;
            mov.f32 %f1, 0f00000000;
            mov.f32 %f2, 0f00000000;
            mov.f32 %f3, 0fBF800000;
            mma.sync.aligned.m16n8k16.row.col.f32.{ty}.{ty}.f32 {{%f4, %f5, %f6, %f7}}, {{%r20, %r21, %r22, %r23}}, {{%r24, %r25}}, {{%f0, %f1, %f2, %f3}};
            shr.u32 %r15, %r1, 2;
            and.b32 %r16, %r1, 3;
            shl.b32 %r17, %r15, 3;
            shl.b32 %r18, %r16, 1;
            add.u32 %r17, %r17, %r18;
            mul.wide.u32 %rd8, %r17, 4;
            add.u64 %rd9, %rd3, %rd8;
            st.global.f32 [%rd9], %f4;
            st.global.f32 [%rd9+4], %f5;
            st.global.f32 [%rd9+256], %f6;
            st.global.f32 [%rd9+260], %f7;
            ret;
        }}
        "#
        )
    }

    #[test]
    fn sm80_cp_async_ldmatrix_and_mma_sync_match_cpu_on_wave32_and_wave64() {
        fn f16_bits(v: f32) -> u16 {
            // Exact for the small multiples of 0.25 used below.
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            if v == 0.0 {
                return sign;
            }
            let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
            sign | ((exp as u16) << 10) | (((bits & 0x7F_FFFF) >> 13) as u16)
        }
        let a: Vec<f32> = (0..256).map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.25).collect(); // 16x16 row-major
        let b: Vec<f32> = (0..128).map(|i| ((i * 5 % 9) as f32 - 4.0) * 0.5).collect(); // b[k][n] logical
        for bf16 in [false, true] {
            let enc = |v: f32| -> [u8; 2] {
                if bf16 {
                    ((v.to_bits() >> 16) as u16).to_le_bytes()
                } else {
                    f16_bits(v).to_le_bytes()
                }
            };
            let a_bytes: Vec<u8> = a.iter().flat_map(|&v| enc(v)).collect();
            for b_row_major in [false, true] {
                let b_bytes: Vec<u8> = if b_row_major {
                    (0..16).flat_map(|k| (0..8).map(move |n| (k, n))).flat_map(|(k, n)| enc(b[k * 8 + n])).collect()
                } else {
                    (0..8).flat_map(|n| (0..16).map(move |k| (k, n))).flat_map(|(k, n)| enc(b[k * 8 + n])).collect()
                };
                let mut want = vec![0.0f32; 128];
                for r in 0..16 {
                    for n in 0..8 {
                        let mut acc = match (r, n % 2) {
                            (0..=7, 0) => 1.0,
                            (8..=15, 1) => -1.0,
                            _ => 0.0,
                        };
                        for k in 0..16 {
                            acc += a[r * 16 + k] * b[k * 8 + n];
                        }
                        want[r * 8 + n] = acc;
                    }
                }
                let ptx = sm80_mma_tile_ptx(b_row_major, bf16);
                // The legalized kernel must also pass Tier 1 LLVM emission (and real llc if present).
                let compiler = amda_compiler::Compiler::with_cache_dir(None);
                let art = compiler
                    .compile_ptx_with_policy(&ptx, IsaTarget::Gfx942, amda_compiler::TierPolicy::ForceTier1)
                    .expect("sm80 Tier 1 compile");
                if let Some(llvm) = art.llvm_ir.as_deref() {
                    amda_compiler::validate_llvm_ir(llvm).expect("sm80 LLVM IR validates");
                }
                for isa in [IsaTarget::Gfx1100, IsaTarget::Gfx942] {
                    let got = execute_ptx_f32_on_backend(
                        Arc::new(MockBackend::with_isa(isa)),
                        &ptx,
                        "mma_tile",
                        [1, 1, 1],
                        [32, 1, 1],
                        0,
                        &[
                            DiffKernelArg::InputBytes(&a_bytes),
                            DiffKernelArg::InputBytes(&b_bytes),
                            DiffKernelArg::OutputF32(128),
                        ],
                    )
                    .expect("mma tile executes");
                    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                        assert!(
                            (g - w).abs() < 1e-3,
                            "isa={isa} bf16={bf16} b_row_major={b_row_major} idx={i}: got {g} want {w}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn sm80_cp_async_zero_fills_bytes_past_src_size() {
        let ptx = r#"
        .version 7.8
        .target sm_80
        .address_size 64
        .visible .entry zfill(.param .u64 pin, .param .u64 pout, .param .u32 sz)
        {
            .shared .align 16 .b8 s[16];
            .reg .b32 %r<8>;
            .reg .b64 %rd<8>;
            ld.param.u64 %rd1, [pin];
            ld.param.u64 %rd2, [pout];
            ld.param.u32 %r1, [sz];
            cvta.to.global.u64 %rd1, %rd1;
            cvta.to.global.u64 %rd2, %rd2;
            mov.u32 %r2, s;
            cp.async.ca.shared.global [%r2], [%rd1], 16, %r1;
            cp.async.wait_all;
            bar.sync 0;
            ld.shared.b32 %r3, [%r2];
            ld.shared.b32 %r4, [%r2+4];
            ld.shared.b32 %r5, [%r2+8];
            ld.shared.b32 %r6, [%r2+12];
            st.global.b32 [%rd2], %r3;
            st.global.b32 [%rd2+4], %r4;
            st.global.b32 [%rd2+8], %r5;
            st.global.b32 [%rd2+12], %r6;
            ret;
        }
        "#;
        let input: Vec<u8> = (1..=16u8).collect();
        let got = execute_ptx_f32_on_backend(
            Arc::new(MockBackend::with_isa(IsaTarget::Gfx942)),
            ptx,
            "zfill",
            [1, 1, 1],
            [1, 1, 1],
            0,
            &[
                DiffKernelArg::InputBytes(&input),
                DiffKernelArg::OutputF32(4),
                DiffKernelArg::ScalarU32(6),
            ],
        )
        .expect("zero-fill kernel executes");
        let bytes: Vec<u8> = got.iter().flat_map(|f| f.to_bits().to_le_bytes()).collect();
        assert_eq!(&bytes[..6], &input[..6]);
        assert!(bytes[6..].iter().all(|&b| b == 0), "bytes past src_size must be zero: {bytes:?}");
    }

    #[test]
    fn hot_kernel_promotes_from_tier0_to_tier1() {
        let rt = Runtime::with_backend(Arc::new(MockBackend::with_isa(IsaTarget::Gfx1100)));
        let ctx = rt.create_context(0).unwrap();
        ctx.set_promote_threshold(3);

        let module = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let func = module.get_function("vector_add").unwrap();
        assert_eq!(func.tier, amda_compiler::CompileTier::Tier0Fast);
        assert_eq!(
            ctx.kernel_tier(func.handle),
            Some((0, amda_compiler::CompileTier::Tier0Fast))
        );
        assert_eq!(ctx.active_kernel_handle(&func), func.handle);
        assert_eq!(
            ctx.active_kernel_tier(&func),
            amda_compiler::CompileTier::Tier0Fast
        );

        let n = 64u32;
        let bytes = (n as usize) * 4;
        let da = ctx.alloc(bytes).unwrap();
        let db = ctx.alloc(bytes).unwrap();
        let dc = ctx.alloc(bytes).unwrap();
        let ha: Vec<f32> = (0..n).map(|i| (i as f32) + 1.0).collect();
        let hb: Vec<f32> = (0..n).map(|i| (i as f32) * 3.0).collect();
        ctx.copy_htod(
            da,
            &ha.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();
        ctx.copy_htod(
            db,
            &hb.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();
        let arg_a = da.to_le_bytes();
        let arg_b = db.to_le_bytes();
        let arg_c = dc.to_le_bytes();
        let arg_n = n.to_le_bytes();

        for launch_idx in 1..=3 {
            ctx.launch_kernel(
                &func,
                [1, 1, 1],
                [64, 1, 1],
                0,
                None,
                &[&arg_a, &arg_b, &arg_c, &arg_n],
            )
            .unwrap();
            let expected_tier = if launch_idx < 3 {
                amda_compiler::CompileTier::Tier0Fast
            } else {
                amda_compiler::CompileTier::Tier1Optimizing
            };
            assert_eq!(ctx.kernel_tier(func.handle), Some((launch_idx, expected_tier)));
            assert_eq!(ctx.active_kernel_tier(&func), expected_tier);
        }

        let promoted_handle = ctx.active_kernel_handle(&func);
        assert_ne!(promoted_handle, func.handle);

        let stats = ctx.tier_stats();
        assert_eq!(stats.tier0_compiles, 1);
        assert_eq!(stats.tier1_compiles, 1);
        assert_eq!(stats.hot_promotions, 1);
        assert_eq!(stats.total_launches, 3);

        ctx.free(da).unwrap();
        ctx.free(db).unwrap();
        ctx.free(dc).unwrap();
        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn promoted_tier1_kernel_handle_dispatches_live_on_subsequent_launches() {
        use amda_hal::DeviceBackend;

        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx1100));
        let rt = Runtime::with_backend(Arc::clone(&mock) as Arc<dyn DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();
        ctx.set_promote_threshold(2);

        let module = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let func = module.get_function("vector_add").unwrap();
        let tier0_handle = func.handle;

        let n = 128u32;
        let bytes = (n as usize) * 4;
        let da = ctx.alloc(bytes).unwrap();
        let db = ctx.alloc(bytes).unwrap();
        let dc = ctx.alloc(bytes).unwrap();

        let ha1: Vec<f32> = (0..n).map(|i| i as f32 * 2.0).collect();
        let hb1: Vec<f32> = (0..n).map(|i| i as f32 + 5.0).collect();
        ctx.copy_htod(
            da,
            &ha1.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();
        ctx.copy_htod(
            db,
            &hb1.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();

        let arg_a = da.to_le_bytes();
        let arg_b = db.to_le_bytes();
        let arg_c = dc.to_le_bytes();
        let arg_n = n.to_le_bytes();

        // Launch 1: stays Tier 0
        ctx.launch_kernel(
            &func,
            [2, 1, 1],
            [64, 1, 1],
            0,
            None,
            &[&arg_a, &arg_b, &arg_c, &arg_n],
        )
        .unwrap();
        assert_eq!(ctx.active_kernel_handle(&func), tier0_handle);
        assert_eq!(
            ctx.active_kernel_tier(&func),
            amda_compiler::CompileTier::Tier0Fast
        );

        // Launch 2: reaches threshold=2 and promotes to live Tier 1 code object & handle
        ctx.launch_kernel(
            &func,
            [2, 1, 1],
            [64, 1, 1],
            0,
            None,
            &[&arg_a, &arg_b, &arg_c, &arg_n],
        )
        .unwrap();
        let tier1_handle = ctx.active_kernel_handle(&func);
        assert_ne!(tier1_handle, tier0_handle);
        assert_eq!(
            ctx.active_kernel_tier(&func),
            amda_compiler::CompileTier::Tier1Optimizing
        );

        // Unload the original Tier 0 code object on MockBackend to prove Launch 3 dispatches
        // the newly loaded Tier 1 KernelHandle rather than the stale Tier 0 handle.
        mock.unload_code_object(module.code_object).unwrap();

        let ha2: Vec<f32> = (0..n).map(|i| (i as f32) * 7.5 - 3.0).collect();
        let hb2: Vec<f32> = (0..n).map(|i| (i as f32) * -1.5 + 10.0).collect();
        ctx.copy_htod(
            da,
            &ha2.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();
        ctx.copy_htod(
            db,
            &hb2.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();

        // Launch 3: dispatches Tier 1 promoted handle and produces exact output
        ctx.launch_kernel(
            &func,
            [2, 1, 1],
            [64, 1, 1],
            0,
            None,
            &[&arg_a, &arg_b, &arg_c, &arg_n],
        )
        .unwrap();

        let mut out_bytes = vec![0u8; bytes];
        ctx.copy_dtoh(&mut out_bytes, dc).unwrap();
        for (i, chunk) in out_bytes.chunks_exact(4).enumerate() {
            let got = f32::from_le_bytes(chunk.try_into().unwrap());
            let exp = ha2[i] + hb2[i];
            assert!((got - exp).abs() < 1e-5, "idx {i}: got {got}, expected {exp}");
        }
        assert_eq!(ctx.tier_stats().hot_promotions, 1);
        assert_eq!(ctx.tier_stats().total_launches, 3);

        ctx.free(da).unwrap();
        ctx.free(db).unwrap();
        ctx.free(dc).unwrap();
    }

    #[test]
    fn trace_flag_parsing() {
        assert!(parse_trace_flag("1"));
        assert!(parse_trace_flag("true"));
        assert!(parse_trace_flag(" TRUE "));
        assert!(!parse_trace_flag("0"));
        assert!(!parse_trace_flag("false"));
        assert!(!parse_trace_flag(""));
    }

    const RELU_SCALE_PTX: &str = r#"
        .version 7.8
        .target sm_80
        .address_size 64
        .visible .entry relu_scale(
            .param .u64 inp,
            .param .u64 out,
            .param .f32 scale,
            .param .u32 n
        ) {
            .reg .pred %p<2>;
            .reg .f32 %f<5>;
            .reg .b32 %r<6>;
            .reg .b64 %rd<8>;
            ld.param.u64 %rd1, [inp];
            ld.param.u64 %rd2, [out];
            ld.param.f32 %f1, [scale];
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
            ld.global.f32 %f2, [%rd6];
            max.f32 %f3, %f2, 0f00000000;
            mul.f32 %f4, %f3, %f1;
            add.s64 %rd7, %rd4, %rd5;
            st.global.f32 [%rd7], %f4;
        $L_EXIT:
            ret;
        }
    "#;

    #[test]
    fn graph_fuses_three_stage_elementwise_chain_into_one_dispatch_bit_exact() {
        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx942));
        let rt = Runtime::with_backend(Arc::clone(&mock) as Arc<dyn amda_hal::DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();
        let mod_vadd = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let fn_vadd = mod_vadd.get_function("vector_add").unwrap();
        let mod_relu = ctx.load_module(RELU_SCALE_PTX.as_bytes()).unwrap();
        let fn_relu = mod_relu.get_function("relu_scale").unwrap();

        let n = 300u32;
        let bytes = (n as usize) * 4;
        let bufs: Vec<u64> = (0..6).map(|_| ctx.alloc(bytes).unwrap()).collect();
        let (d_a, d_b, d_t1, d_t2, d_out_u, d_out_f) =
            (bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5]);
        let ha: Vec<u8> = (0..n).flat_map(|i| ((i as f32) - 150.0).to_le_bytes()).collect();
        let hb: Vec<u8> = (0..n).flat_map(|i| (((i % 13) as f32) * 0.75 - 3.0).to_le_bytes()).collect();
        ctx.copy_htod(d_a, &ha).unwrap();
        ctx.copy_htod(d_b, &hb).unwrap();

        let (s1, s2) = (1.5f32.to_le_bytes(), 0.25f32.to_le_bytes());
        let n_b = n.to_le_bytes();
        let build = |out: u64| {
            let mut g = ExecutionGraph::new();
            let ka0 = pack_kernargs(
                &fn_vadd.metadata,
                &[&d_a.to_le_bytes(), &d_b.to_le_bytes(), &d_t1.to_le_bytes(), &n_b],
            )
            .unwrap();
            let ka1 = pack_kernargs(
                &fn_relu.metadata,
                &[&d_t1.to_le_bytes(), &d_t2.to_le_bytes(), &s1, &n_b],
            )
            .unwrap();
            let ka2 = pack_kernargs(
                &fn_relu.metadata,
                &[&d_t2.to_le_bytes(), &out.to_le_bytes(), &s2, &n_b],
            )
            .unwrap();
            let k0 = g.add_kernel_node(&fn_vadd, [3, 1, 1], [128, 1, 1], 0, ka0, &[]).unwrap();
            let k1 = g.add_kernel_node(&fn_relu, [3, 1, 1], [128, 1, 1], 0, ka1, &[k0]).unwrap();
            g.add_kernel_node(&fn_relu, [3, 1, 1], [128, 1, 1], 0, ka2, &[k1]).unwrap();
            g
        };

        let exec_u = ctx.instantiate_graph_with_fusion(&build(d_out_u), false).unwrap();
        assert_eq!(exec_u.step_count(), 3);
        ctx.launch_graph(&exec_u, None).unwrap();
        ctx.synchronize().unwrap();

        let exec_f = ctx.instantiate_graph_with_fusion(&build(d_out_f), true).unwrap();
        assert_eq!(exec_f.step_count(), 1, "A -> B -> C must collapse into one fused kernel");
        assert_eq!(exec_f.fused_pairs(), 2);
        let k_before = mock.stats().kernels_dispatched;
        ctx.launch_graph(&exec_f, None).unwrap();
        ctx.synchronize().unwrap();
        assert_eq!(mock.stats().kernels_dispatched - k_before, 1);

        let mut raw_u = vec![0u8; bytes];
        let mut raw_f = vec![0u8; bytes];
        ctx.copy_dtoh(&mut raw_u, d_out_u).unwrap();
        ctx.copy_dtoh(&mut raw_f, d_out_f).unwrap();
        assert_eq!(raw_u, raw_f);
        // Spot-check the math: relu(relu(a + b) * 1.5) * 0.25.
        for i in [0usize, 151, 299] {
            let a = i as f32 - 150.0;
            let b = ((i % 13) as f32) * 0.75 - 3.0;
            let want = ((a + b).max(0.0) * 1.5).max(0.0) * 0.25;
            let got = f32::from_le_bytes(raw_f[i * 4..i * 4 + 4].try_into().unwrap());
            assert_eq!(got, want);
        }
        for b in bufs {
            ctx.free(b).unwrap();
        }
    }

    #[test]
    fn graph_auto_fusion_merges_pipeline_bit_exact() {
        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx1100));
        let rt = Runtime::with_backend(Arc::clone(&mock) as Arc<dyn amda_hal::DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();

        let mod_vadd = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let fn_vadd = mod_vadd.get_function("vector_add").unwrap();
        let mod_relu = ctx.load_module(RELU_SCALE_PTX.as_bytes()).unwrap();
        let fn_relu = mod_relu.get_function("relu_scale").unwrap();

        let n = 300u32;
        let bytes = (n as usize) * 4;
        let d_a = ctx.alloc(bytes).unwrap();
        let d_b = ctx.alloc(bytes).unwrap();
        let d_tmp = ctx.alloc(bytes).unwrap();
        let d_out_unfused = ctx.alloc(bytes).unwrap();
        let d_out_fused = ctx.alloc(bytes).unwrap();

        let ha: Vec<f32> = (0..n).map(|i| (i as f32) - 100.0).collect();
        let hb: Vec<f32> = (0..n).map(|i| ((i % 17) as f32) * 0.5 - 4.0).collect();
        ctx.copy_htod(
            d_a,
            &ha.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();
        ctx.copy_htod(
            d_b,
            &hb.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();

        let scale = 1.75f32;
        let arg_a = d_a.to_le_bytes();
        let arg_b = d_b.to_le_bytes();
        let arg_tmp = d_tmp.to_le_bytes();
        let arg_out_u = d_out_unfused.to_le_bytes();
        let arg_out_f = d_out_fused.to_le_bytes();
        let arg_scale = scale.to_le_bytes();
        let arg_n = n.to_le_bytes();

        let ka_prod =
            pack_kernargs(&fn_vadd.metadata, &[&arg_a, &arg_b, &arg_tmp, &arg_n]).unwrap();
        let ka_cons_u =
            pack_kernargs(&fn_relu.metadata, &[&arg_tmp, &arg_out_u, &arg_scale, &arg_n])
                .unwrap();
        let ka_cons_f =
            pack_kernargs(&fn_relu.metadata, &[&arg_tmp, &arg_out_f, &arg_scale, &arg_n])
                .unwrap();

        let mut graph_u = ExecutionGraph::new();
        let n0 = graph_u
            .add_kernel_node(&fn_vadd, [3, 1, 1], [128, 1, 1], 0, ka_prod.clone(), &[])
            .unwrap();
        graph_u
            .add_kernel_node(&fn_relu, [3, 1, 1], [128, 1, 1], 0, ka_cons_u, &[n0])
            .unwrap();
        let exec_u = ctx.instantiate_graph_with_fusion(&graph_u, false).unwrap();
        assert_eq!(exec_u.step_count(), 2);
        assert_eq!(exec_u.fused_pairs(), 0);

        let k_before_u = mock.stats().kernels_dispatched;
        ctx.launch_graph(&exec_u, None).unwrap();
        ctx.synchronize().unwrap();
        assert_eq!(mock.stats().kernels_dispatched - k_before_u, 2);

        let mut graph_f = ExecutionGraph::new();
        let m0 = graph_f
            .add_kernel_node(&fn_vadd, [3, 1, 1], [128, 1, 1], 0, ka_prod, &[])
            .unwrap();
        graph_f
            .add_kernel_node(&fn_relu, [3, 1, 1], [128, 1, 1], 0, ka_cons_f, &[m0])
            .unwrap();
        let exec_f = ctx.instantiate_graph_with_fusion(&graph_f, true).unwrap();
        assert_eq!(exec_f.step_count(), 1);
        assert_eq!(exec_f.fused_pairs(), 1);

        let k_before_f = mock.stats().kernels_dispatched;
        ctx.launch_graph(&exec_f, None).unwrap();
        ctx.synchronize().unwrap();
        assert_eq!(mock.stats().kernels_dispatched - k_before_f, 1);

        let mut raw_u = vec![0u8; bytes];
        let mut raw_f = vec![0u8; bytes];
        ctx.copy_dtoh(&mut raw_u, d_out_unfused).unwrap();
        ctx.copy_dtoh(&mut raw_f, d_out_fused).unwrap();
        assert_eq!(raw_u, raw_f);

        ctx.free(d_a).unwrap();
        ctx.free(d_b).unwrap();
        ctx.free(d_tmp).unwrap();
        ctx.free(d_out_unfused).unwrap();
        ctx.free(d_out_fused).unwrap();
        ctx.unload_module(mod_vadd).unwrap();
        ctx.unload_module(mod_relu).unwrap();
    }

    #[test]
    fn graph_replay_synchronizes_pending_aql_before_host_copies_and_memset() {
        use amda_hal::{
            decode_aql_header, AqlPacketType, CodeObjectId, DeviceBackend, DeviceInfo, HalError,
            KernelHandle, QueueId, SignalId,
        };
        use std::sync::Mutex;

        /// Wrapper backend that defers `KernelDispatch` AQL packets until a `BarrierAnd` packet
        /// (from `stream.synchronize`) flushes the queue, modeling `/dev/kfd`'s asynchronous CP ring.
        struct DeferredQueueBackend {
            inner: Arc<MockBackend>,
            deferred: Mutex<Vec<(QueueId, [u8; 64])>>,
        }

        impl DeviceBackend for DeferredQueueBackend {
            fn devices(&self) -> &[DeviceInfo] {
                self.inner.devices()
            }
            fn alloc_vram(&self, device: usize, size: usize, align: usize) -> Result<u64, HalError> {
                self.inner.alloc_vram(device, size, align)
            }
            fn free_vram(&self, device: usize, ptr: u64) -> Result<(), HalError> {
                self.inner.free_vram(device, ptr)
            }
            fn copy_htod(&self, device: usize, dst: u64, src: &[u8]) -> Result<(), HalError> {
                self.inner.copy_htod(device, dst, src)
            }
            fn copy_dtoh(&self, device: usize, dst: &mut [u8], src: u64) -> Result<(), HalError> {
                self.inner.copy_dtoh(device, dst, src)
            }
            fn copy_dtod(&self, device: usize, dst: u64, src: u64, len: usize) -> Result<(), HalError> {
                self.inner.copy_dtod(device, dst, src, len)
            }
            fn create_queue(&self, device: usize, ring_size: usize) -> Result<QueueId, HalError> {
                self.inner.create_queue(device, ring_size)
            }
            fn destroy_queue(&self, queue: QueueId) -> Result<(), HalError> {
                self.inner.destroy_queue(queue)
            }
            fn create_signal(&self, initial_value: i64) -> Result<SignalId, HalError> {
                self.inner.create_signal(initial_value)
            }
            fn destroy_signal(&self, signal: SignalId) -> Result<(), HalError> {
                self.inner.destroy_signal(signal)
            }
            fn signal_store(&self, signal: SignalId, value: i64) -> Result<(), HalError> {
                self.inner.signal_store(signal, value)
            }
            fn signal_load(&self, signal: SignalId) -> Result<i64, HalError> {
                self.inner.signal_load(signal)
            }
            fn signal_wait(&self, signal: SignalId, expected: i64) -> Result<(), HalError> {
                self.inner.signal_wait(signal, expected)
            }
            fn load_code_object(&self, device: usize, hsaco: &[u8]) -> Result<CodeObjectId, HalError> {
                self.inner.load_code_object(device, hsaco)
            }
            fn unload_code_object(&self, obj: CodeObjectId) -> Result<(), HalError> {
                self.inner.unload_code_object(obj)
            }
            fn get_kernel(
                &self,
                obj: CodeObjectId,
                name: &str,
            ) -> Result<(KernelHandle, amda_elf::KernelMetadata), HalError> {
                self.inner.get_kernel(obj, name)
            }
            fn submit_aql_packet(&self, queue: QueueId, packet: &[u8; 64]) -> Result<(), HalError> {
                let (pkt_type, _, _, _) =
                    decode_aql_header(u16::from_le_bytes([packet[0], packet[1]]));
                if pkt_type == AqlPacketType::KernelDispatch as u8 {
                    let pkt = amda_hal::KernelDispatchPacket::from_bytes(packet);
                    if pkt.completion_signal == 0 {
                        // Graph AQL packets have completion_signal == 0: hold in flight until barrier!
                        self.deferred
                            .lock()
                            .expect("deferred lock")
                            .push((queue, *packet));
                        return Ok(());
                    }
                }
                let pending: Vec<(QueueId, [u8; 64])> = std::mem::take(
                    &mut *self.deferred.lock().expect("deferred lock"),
                );
                for (q, p) in pending {
                    self.inner.submit_aql_packet(q, &p)?;
                }
                self.inner.submit_aql_packet(queue, packet)
            }
        }

        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx1100));
        let deferred = Arc::new(DeferredQueueBackend {
            inner: Arc::clone(&mock),
            deferred: Mutex::new(Vec::new()),
        });
        let rt = Runtime::with_backend(deferred as Arc<dyn DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();

        let mod_vadd = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let fn_vadd = mod_vadd.get_function("vector_add").unwrap();
        let mod_relu = ctx.load_module(RELU_SCALE_PTX.as_bytes()).unwrap();
        let fn_relu = mod_relu.get_function("relu_scale").unwrap();

        let n = 64u32;
        let bytes = (n as usize) * 4;
        let d_a = ctx.alloc(bytes).unwrap();
        let d_b = ctx.alloc(bytes).unwrap();
        let d_mid1 = ctx.alloc(bytes).unwrap();
        let d_mid2 = ctx.alloc(bytes).unwrap();
        let d_out = ctx.alloc(bytes).unwrap();

        let hb: Vec<f32> = (0..n).map(|i| (i as f32) + 2.5).collect();
        let hb_bytes: Vec<u8> = hb.iter().flat_map(|v| v.to_le_bytes()).collect();
        // Pre-poison d_a with non-zero bytes so MemsetD8(0) -> Kernel must clear d_a first.
        ctx.copy_htod(d_a, &vec![0xFFu8; bytes]).unwrap();

        let scale = 2.0f32;
        let arg_a = d_a.to_le_bytes();
        let arg_b = d_b.to_le_bytes();
        let arg_mid1 = d_mid1.to_le_bytes();
        let arg_mid2 = d_mid2.to_le_bytes();
        let arg_out = d_out.to_le_bytes();
        let arg_scale = scale.to_le_bytes();
        let arg_n = n.to_le_bytes();

        let ka_vadd =
            pack_kernargs(&fn_vadd.metadata, &[&arg_a, &arg_b, &arg_mid1, &arg_n]).unwrap();
        let ka_relu =
            pack_kernargs(&fn_relu.metadata, &[&arg_mid2, &arg_out, &arg_scale, &arg_n]).unwrap();

        let mut host_readback = vec![0u8; bytes];

        // Graph: MemsetD8(d_a = 0) -> MemcpyHtoD(d_b = hb) -> Kernel(vadd -> d_mid1)
        //        -> MemcpyDtoD(d_mid2 <- d_mid1) -> Kernel(relu -> d_out) -> MemcpyDtoH(host <- d_out)
        let mut graph = ExecutionGraph::new();
        let s0 = graph.add_memset_d8_node(d_a, 0, bytes, &[]).unwrap();
        let s1 = graph.add_memcpy_htod_node(d_b, hb_bytes, &[s0]).unwrap();
        let s2 = graph
            .add_kernel_node(&fn_vadd, [1, 1, 1], [64, 1, 1], 0, ka_vadd, &[s1])
            .unwrap();
        let s3 = graph
            .add_memcpy_dtod_node(d_mid2, d_mid1, bytes, &[s2])
            .unwrap();
        let s4 = graph
            .add_kernel_node(&fn_relu, [1, 1, 1], [64, 1, 1], 0, ka_relu, &[s3])
            .unwrap();
        graph
            .add_memcpy_dtoh_node(host_readback.as_mut_ptr() as usize, d_out, bytes, &[s4])
            .unwrap();

        let exec = ctx.instantiate_graph(&graph).unwrap();
        let barriers_before = mock.stats().barriers_processed;
        ctx.launch_graph(&exec, None).unwrap();
        ctx.synchronize().unwrap();
        // At least 2 barriers synchronized in-flight kernels before MemcpyDtoD and MemcpyDtoH (+ final sync).
        assert!(mock.stats().barriers_processed - barriers_before >= 2);

        for (i, chunk) in host_readback.chunks_exact(4).enumerate() {
            let got = f32::from_le_bytes(chunk.try_into().unwrap());
            let exp = (0.0f32 + hb[i]).max(0.0) * scale;
            assert!((got - exp).abs() < 1e-5, "idx {i}: got {got}, expected {exp}");
        }

        ctx.free(d_a).unwrap();
        ctx.free(d_b).unwrap();
        ctx.free(d_mid1).unwrap();
        ctx.free(d_mid2).unwrap();
        ctx.free(d_out).unwrap();
        ctx.unload_module(mod_vadd).unwrap();
        ctx.unload_module(mod_relu).unwrap();
    }

    #[test]
    fn event_elapsed_prefers_hardware_signal_timestamps_and_checks_readiness() {
        use amda_hal::{
            CodeObjectId, DeviceBackend, DeviceInfo, HalError, KernelHandle, QueueId, SignalId,
        };
        use std::collections::HashMap;
        use std::sync::Mutex;

        struct TimestampMockBackend {
            inner: MockBackend,
            timestamps: Mutex<HashMap<SignalId, (u64, u64)>>,
        }

        impl DeviceBackend for TimestampMockBackend {
            fn devices(&self) -> &[DeviceInfo] {
                self.inner.devices()
            }
            fn alloc_vram(&self, d: usize, s: usize, a: usize) -> Result<u64, HalError> {
                self.inner.alloc_vram(d, s, a)
            }
            fn free_vram(&self, d: usize, p: u64) -> Result<(), HalError> {
                self.inner.free_vram(d, p)
            }
            fn copy_htod(&self, d: usize, dst: u64, src: &[u8]) -> Result<(), HalError> {
                self.inner.copy_htod(d, dst, src)
            }
            fn copy_dtoh(&self, d: usize, dst: &mut [u8], src: u64) -> Result<(), HalError> {
                self.inner.copy_dtoh(d, dst, src)
            }
            fn copy_dtod(&self, d: usize, dst: u64, src: u64, len: usize) -> Result<(), HalError> {
                self.inner.copy_dtod(d, dst, src, len)
            }
            fn create_queue(&self, d: usize, r: usize) -> Result<QueueId, HalError> {
                self.inner.create_queue(d, r)
            }
            fn destroy_queue(&self, q: QueueId) -> Result<(), HalError> {
                self.inner.destroy_queue(q)
            }
            fn create_signal(&self, init: i64) -> Result<SignalId, HalError> {
                self.inner.create_signal(init)
            }
            fn destroy_signal(&self, s: SignalId) -> Result<(), HalError> {
                self.inner.destroy_signal(s)
            }
            fn signal_store(&self, s: SignalId, v: i64) -> Result<(), HalError> {
                self.inner.signal_store(s, v)
            }
            fn signal_load(&self, s: SignalId) -> Result<i64, HalError> {
                self.inner.signal_load(s)
            }
            fn signal_wait(&self, s: SignalId, exp: i64) -> Result<(), HalError> {
                self.inner.signal_wait(s, exp)
            }
            fn signal_timestamps_ns(&self, s: SignalId) -> Result<Option<(u64, u64)>, HalError> {
                Ok(self.timestamps.lock().unwrap().get(&s).copied())
            }
            fn load_code_object(&self, d: usize, h: &[u8]) -> Result<CodeObjectId, HalError> {
                self.inner.load_code_object(d, h)
            }
            fn unload_code_object(&self, o: CodeObjectId) -> Result<(), HalError> {
                self.inner.unload_code_object(o)
            }
            fn get_kernel(
                &self,
                o: CodeObjectId,
                n: &str,
            ) -> Result<(KernelHandle, amda_elf::KernelMetadata), HalError> {
                self.inner.get_kernel(o, n)
            }
            fn submit_aql_packet(&self, q: QueueId, p: &[u8; 64]) -> Result<(), HalError> {
                self.inner.submit_aql_packet(q, p)
            }
        }

        let ts_backend = Arc::new(TimestampMockBackend {
            inner: MockBackend::with_isa(IsaTarget::Gfx1100),
            timestamps: Mutex::new(HashMap::new()),
        });
        let rt = Runtime::with_backend(Arc::clone(&ts_backend) as Arc<dyn DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();

        let ev_start = ctx.create_event(0).unwrap();
        let ev_end = ctx.create_event(0).unwrap();
        assert_eq!(ev_start.current_signal_id(), None);
        ctx.record_event(&ev_start, None).unwrap();
        ctx.record_event(&ev_end, None).unwrap();

        let start_sig = ev_start.current_signal_id().unwrap();
        let end_sig = ev_end.current_signal_id().unwrap();

        // Simulate in-flight end event -> must return NotReady
        ts_backend.signal_store(end_sig, 1).unwrap();
        assert_eq!(
            ctx.event_elapsed_ms(&ev_start, &ev_end),
            Err(RuntimeError::NotReady)
        );

        // Mark completed and inject exact hardware timestamps including end_t0 == 0 and signed delta
        ts_backend.signal_store(end_sig, 0).unwrap();
        ts_backend
            .timestamps
            .lock()
            .unwrap()
            .insert(start_sig, (0, 0));
        ts_backend
            .timestamps
            .lock()
            .unwrap()
            .insert(end_sig, (5_000_000, 12_500_000));

        let ms = ctx.event_elapsed_ms(&ev_start, &ev_end).unwrap();
        assert!((ms - 12.5).abs() < 1e-4, "expected 12.5 ms, got {ms}");
        let rev_ms = ctx.event_elapsed_ms(&ev_end, &ev_start).unwrap();
        assert!((rev_ms + 12.5).abs() < 1e-4, "expected -12.5 ms, got {rev_ms}");

        // Re-recording an in-flight event retires old_sig and allocates a fresh signal
        ts_backend.signal_store(end_sig, 1).unwrap();
        ctx.record_event(&ev_end, None).unwrap();
        let new_end_sig = ev_end.current_signal_id().unwrap();
        assert_ne!(new_end_sig, end_sig);
        assert_eq!(ts_backend.signal_load(end_sig).unwrap(), 1);
        ts_backend.signal_store(end_sig, 0).unwrap();

        let ev_notime = ctx.create_event(CU_EVENT_DISABLE_TIMING).unwrap();
        ctx.record_event(&ev_notime, None).unwrap();
        assert!(matches!(
            ctx.event_elapsed_ms(&ev_start, &ev_notime),
            Err(RuntimeError::InvalidHandle(_))
        ));
        ctx.destroy_event(ev_notime).unwrap();

        ctx.destroy_event(ev_start).unwrap();
        ctx.destroy_event(ev_end).unwrap();
    }

    #[test]
    fn dirty_queues_stay_async_across_launches_and_flush_on_host_ops_and_fusion_guards() {
        use amda_hal::{
            decode_aql_header, AqlPacketType, CodeObjectId, DeviceBackend, DeviceInfo, HalError,
            KernelHandle, QueueId, SignalId,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Mutex;

        struct CountingDeferredBackend {
            inner: Arc<MockBackend>,
            deferred: Mutex<Vec<(QueueId, [u8; 64])>>,
            signals_created: AtomicUsize,
            fail_next_wait: Mutex<bool>,
        }

        impl DeviceBackend for CountingDeferredBackend {
            fn devices(&self) -> &[DeviceInfo] {
                self.inner.devices()
            }
            fn alloc_vram(&self, d: usize, s: usize, a: usize) -> Result<u64, HalError> {
                self.inner.alloc_vram(d, s, a)
            }
            fn free_vram(&self, d: usize, p: u64) -> Result<(), HalError> {
                self.inner.free_vram(d, p)
            }
            fn copy_htod(&self, d: usize, dst: u64, src: &[u8]) -> Result<(), HalError> {
                self.inner.copy_htod(d, dst, src)
            }
            fn copy_dtoh(&self, d: usize, dst: &mut [u8], src: u64) -> Result<(), HalError> {
                self.inner.copy_dtoh(d, dst, src)
            }
            fn copy_dtod(&self, d: usize, dst: u64, src: u64, len: usize) -> Result<(), HalError> {
                self.inner.copy_dtod(d, dst, src, len)
            }
            fn create_queue(&self, d: usize, r: usize) -> Result<QueueId, HalError> {
                self.inner.create_queue(d, r)
            }
            fn destroy_queue(&self, q: QueueId) -> Result<(), HalError> {
                self.inner.destroy_queue(q)
            }
            fn create_signal(&self, init: i64) -> Result<SignalId, HalError> {
                self.signals_created.fetch_add(1, Ordering::Relaxed);
                self.inner.create_signal(init)
            }
            fn destroy_signal(&self, s: SignalId) -> Result<(), HalError> {
                self.inner.destroy_signal(s)
            }
            fn signal_store(&self, s: SignalId, v: i64) -> Result<(), HalError> {
                self.inner.signal_store(s, v)
            }
            fn signal_load(&self, s: SignalId) -> Result<i64, HalError> {
                self.inner.signal_load(s)
            }
            fn signal_wait(&self, s: SignalId, exp: i64) -> Result<(), HalError> {
                let mut fail = self.fail_next_wait.lock().unwrap();
                if *fail {
                    *fail = false;
                    return Err(HalError::ExecutionError("simulated wait timeout".to_owned()));
                }
                drop(fail);
                self.inner.signal_wait(s, exp)
            }
            fn load_code_object(&self, d: usize, h: &[u8]) -> Result<CodeObjectId, HalError> {
                self.inner.load_code_object(d, h)
            }
            fn unload_code_object(&self, o: CodeObjectId) -> Result<(), HalError> {
                self.inner.unload_code_object(o)
            }
            fn get_kernel(
                &self,
                o: CodeObjectId,
                n: &str,
            ) -> Result<(KernelHandle, amda_elf::KernelMetadata), HalError> {
                self.inner.get_kernel(o, n)
            }
            fn submit_aql_packet(&self, queue: QueueId, packet: &[u8; 64]) -> Result<(), HalError> {
                let (pkt_type, _, _, _) =
                    decode_aql_header(u16::from_le_bytes([packet[0], packet[1]]));
                if pkt_type == AqlPacketType::KernelDispatch as u8 {
                    let pkt = amda_hal::KernelDispatchPacket::from_bytes(packet);
                    if pkt.completion_signal == 0 {
                        self.deferred.lock().unwrap().push((queue, *packet));
                        return Ok(());
                    }
                }
                let pending: Vec<(QueueId, [u8; 64])> =
                    std::mem::take(&mut *self.deferred.lock().unwrap());
                for (q, p) in pending {
                    self.inner.submit_aql_packet(q, &p)?;
                }
                self.inner.submit_aql_packet(queue, packet)
            }
        }

        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx1100));
        let backend = Arc::new(CountingDeferredBackend {
            inner: Arc::clone(&mock),
            deferred: Mutex::new(Vec::new()),
            signals_created: AtomicUsize::new(0),
            fail_next_wait: Mutex::new(false),
        });
        let rt = Runtime::with_backend(Arc::clone(&backend) as Arc<dyn DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();
        ctx.set_promote_threshold(2);
        // This section exercises the blocking launch path's signal pooling and quarantine logic.
        ctx.set_sync_launch(true);

        let mod_vadd = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let fn_vadd = mod_vadd.get_function("vector_add").unwrap();
        let mod_relu = ctx.load_module(RELU_SCALE_PTX.as_bytes()).unwrap();
        let fn_relu = mod_relu.get_function("relu_scale").unwrap();

        let n = 64u32;
        let bytes = (n as usize) * 4;
        let d_a = ctx.alloc(bytes).unwrap();
        let d_b = ctx.alloc(bytes).unwrap();
        let d_tmp = ctx.alloc(bytes).unwrap();
        let d_out = ctx.alloc(bytes).unwrap();

        let ha: Vec<f32> = (0..n).map(|i| i as f32 + 1.0).collect();
        let hb: Vec<f32> = (0..n).map(|i| i as f32 * 2.0).collect();
        ctx.copy_htod(
            d_a,
            &ha.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();
        ctx.copy_htod(
            d_b,
            &hb.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();

        let arg_a = d_a.to_le_bytes();
        let arg_b = d_b.to_le_bytes();
        let arg_tmp = d_tmp.to_le_bytes();
        let arg_out = d_out.to_le_bytes();
        let scale = 1.5f32;
        let arg_scale = scale.to_le_bytes();
        let arg_n = n.to_le_bytes();

        // Signal pooling across repeated launches + Tier 1 promotion
        ctx.launch_kernel(&fn_vadd, [1, 1, 1], [64, 1, 1], 0, None, &[&arg_a, &arg_b, &arg_tmp, &arg_n])
            .unwrap();
        let sigs_after_first = backend.signals_created.load(Ordering::Relaxed);
        ctx.launch_kernel(&fn_vadd, [1, 1, 1], [64, 1, 1], 0, None, &[&arg_a, &arg_b, &arg_tmp, &arg_n])
            .unwrap();
        assert_eq!(backend.signals_created.load(Ordering::Relaxed), sigs_after_first);
        assert_eq!(ctx.pooled_signal_count(), 1);
        assert_eq!(
            ctx.active_kernel_tier(&fn_vadd),
            amda_compiler::CompileTier::Tier1Optimizing
        );

        // Quarantining signal & kernarg_ptr on signal_wait error
        let active_before_err = ctx.memory_stats().active_allocations;
        *backend.fail_next_wait.lock().unwrap() = true;
        assert!(ctx
            .launch_kernel(&fn_vadd, [1, 1, 1], [64, 1, 1], 0, None, &[&arg_a, &arg_b, &arg_tmp, &arg_n])
            .is_err());
        assert_eq!(ctx.pooled_signal_count(), 0);
        assert_eq!(ctx.memory_stats().active_allocations, active_before_err + 1);

        // Graph fusion guard: interior slice `d_tmp + 16` in MemcpyDtoH must block fusion AND not bump TierStats!
        let stats_before_graph = ctx.tier_stats();
        let ka_prod = pack_kernargs(&fn_vadd.metadata, &[&arg_a, &arg_b, &arg_tmp, &arg_n]).unwrap();
        let ka_cons = pack_kernargs(&fn_relu.metadata, &[&arg_tmp, &arg_out, &arg_scale, &arg_n]).unwrap();
        let mut slice_readback = [0u8; 16];
        let mut g_interior = ExecutionGraph::new();
        let n0 = g_interior
            .add_kernel_node(&fn_vadd, [1, 1, 1], [64, 1, 1], 0, ka_prod.clone(), &[])
            .unwrap();
        let n1 = g_interior
            .add_kernel_node(&fn_relu, [1, 1, 1], [64, 1, 1], 0, ka_cons.clone(), &[n0])
            .unwrap();
        g_interior
            .add_memcpy_dtoh_node(slice_readback.as_mut_ptr() as usize, d_tmp + 16, 16, &[n1])
            .unwrap();
        let exec_interior = ctx.instantiate_graph_with_fusion(&g_interior, true).unwrap();
        assert_eq!(exec_interior.fused_pairs(), 0);
        assert_eq!(ctx.tier_stats(), stats_before_graph);

        // Conflicting incoming edge `(0, 2)` on pair `(1, 2)` must also block fusion
        let mut g_edge = ExecutionGraph::new();
        let e0 = g_edge.add_barrier_node(&[]).unwrap();
        let e1 = g_edge
            .add_kernel_node(&fn_vadd, [1, 1, 1], [64, 1, 1], 0, ka_prod, &[e0])
            .unwrap();
        g_edge
            .add_kernel_node(&fn_relu, [1, 1, 1], [64, 1, 1], 0, ka_cons, &[e0, e1])
            .unwrap();
        let exec_edge = ctx.instantiate_graph_with_fusion(&g_edge, true).unwrap();
        assert_eq!(exec_edge.fused_pairs(), 0);

        // Pure-GPU graph using promoted fn_vadd stays async across back-to-back launches, then flushes before copy_dtoh!
        mock.unload_code_object(mod_vadd.code_object).unwrap();
        let mut g_async = ExecutionGraph::new();
        let raw_args = vec![
            arg_a.to_vec(),
            arg_b.to_vec(),
            arg_out.to_vec(),
            arg_n.to_vec(),
        ];
        let ka_out = pack_kernargs(&fn_vadd.metadata, &[&arg_a, &arg_b, &arg_out, &arg_n]).unwrap();
        g_async
            .add_kernel_node_with_args(&fn_vadd, [1, 1, 1], [64, 1, 1], 0, ka_out, raw_args, &[])
            .unwrap();
        let exec_async = ctx.instantiate_graph_with_fusion(&g_async, false).unwrap();

        let barriers_before = mock.stats().barriers_processed;
        ctx.launch_graph(&exec_async, None).unwrap();
        ctx.launch_graph(&exec_async, None).unwrap();
        assert_eq!(ctx.dirty_queue_count(), 1);
        // Zero barriers emitted during back-to-back async launches!
        assert_eq!(mock.stats().barriers_processed, barriers_before);
        assert_eq!(backend.deferred.lock().unwrap().len(), 2);

        // Host copy_dtoh automatically flushes dirty_queues before reading d_out!
        let mut host_out = vec![0u8; bytes];
        ctx.copy_dtoh(&mut host_out, d_out).unwrap();
        assert_eq!(ctx.dirty_queue_count(), 0);
        assert_eq!(backend.deferred.lock().unwrap().len(), 0);
        for (i, chunk) in host_out.chunks_exact(4).enumerate() {
            let got = f32::from_le_bytes(chunk.try_into().unwrap());
            assert!((got - (ha[i] + hb[i])).abs() < 1e-5);
        }

        // VMM safety checks on Context::free and huge vmm_address_reserve
        let va = ctx.vmm_address_reserve(VMM_GRANULARITY, 0).unwrap();
        assert!(matches!(ctx.free(va), Err(RuntimeError::InvalidArgument(_))));
        let too_huge = (ctx.device_info().vram_bytes as usize) + VMM_GRANULARITY;
        assert!(matches!(
            ctx.vmm_address_reserve(too_huge, 0),
            Err(RuntimeError::Hal(HalError::OutOfMemory(_)))
        ));
        ctx.vmm_address_free(va, VMM_GRANULARITY).unwrap();

        ctx.free(d_a).unwrap();
        ctx.free(d_b).unwrap();
        ctx.free(d_tmp).unwrap();
        ctx.free(d_out).unwrap();
        ctx.unload_module(mod_relu).unwrap();
    }

    #[test]
    fn static_activation_aliasing_packs_three_kernel_stages_into_shared_vram_bit_exact() {
        let rt = Runtime::with_backend(Arc::new(MockBackend::with_isa(IsaTarget::Gfx1100)));
        let ctx = rt.create_context(0).unwrap();

        let mod_vadd = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let fn_vadd = mod_vadd.get_function("vector_add").unwrap();
        let mod_relu = ctx.load_module(RELU_SCALE_PTX.as_bytes()).unwrap();
        let fn_relu = mod_relu.get_function("relu_scale").unwrap();

        let n = 256u32;
        let bytes = (n as usize) * 4; // 1024 bytes (256-byte aligned)

        let d_in0 = ctx.alloc(bytes).unwrap();
        let d_in1 = ctx.alloc(bytes).unwrap();
        let d_mid = ctx.alloc(bytes).unwrap();
        let d_out_aliased = ctx.alloc(bytes).unwrap();
        let d_out_ref = ctx.alloc(bytes).unwrap();

        let h_in0: Vec<f32> = (0..n).map(|i| (i as f32) * 1.25 - 60.0).collect();
        let h_in1: Vec<f32> = (0..n).map(|i| ((i % 19) as f32) * 2.5 - 15.0).collect();
        ctx.copy_htod(
            d_in0,
            &h_in0.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();
        ctx.copy_htod(
            d_in1,
            &h_in1.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();

        // Reference execution with two distinct physical intermediate buffers
        let ref_buf_a = ctx.alloc(bytes).unwrap();
        let ref_buf_b = ctx.alloc(bytes).unwrap();
        let scale0 = 1.5f32;
        let scale1 = 0.75f32;
        let arg_n = n.to_le_bytes();
        let arg_s0 = scale0.to_le_bytes();
        let arg_s1 = scale1.to_le_bytes();

        // Reference pipeline:
        // Step 0 (Kernel stage 1): buf_a = d_in0 + d_in1
        // Step 1 (Kernel stage 2): d_mid = relu(buf_a) * scale0  [buf_a dies at step 1]
        // Step 2 (MemcpyDtoD):     buf_b = d_mid                 [buf_b born at step 2]
        // Step 3 (Kernel stage 3): d_out = (buf_b + d_in1)       [buf_b dies at step 3]
        ctx.launch_kernel(
            &fn_vadd,
            [2, 1, 1],
            [128, 1, 1],
            0,
            None,
            &[
                &d_in0.to_le_bytes(),
                &d_in1.to_le_bytes(),
                &ref_buf_a.to_le_bytes(),
                &arg_n,
            ],
        )
        .unwrap();
        ctx.launch_kernel(
            &fn_relu,
            [4, 1, 1],
            [64, 1, 1],
            0,
            None,
            &[
                &ref_buf_a.to_le_bytes(),
                &d_mid.to_le_bytes(),
                &arg_s0,
                &arg_n,
            ],
        )
        .unwrap();
        ctx.copy_dtod(ref_buf_b, d_mid, bytes).unwrap();
        ctx.launch_kernel(
            &fn_vadd,
            [2, 1, 1],
            [128, 1, 1],
            0,
            None,
            &[
                &ref_buf_b.to_le_bytes(),
                &d_in1.to_le_bytes(),
                &d_out_ref.to_le_bytes(),
                &arg_n,
            ],
        )
        .unwrap();
        ctx.free(ref_buf_a).unwrap();
        ctx.free(ref_buf_b).unwrap();
        ctx.memset_d8(d_mid, 0, bytes).unwrap();

        // Build ExecutionGraph with 2 non-overlapping transient buffers:
        // `buf_a` live in steps 0..=1, `buf_b` live in steps 2..=3!
        let mut graph = ExecutionGraph::new();
        let logical_buf_a: u64 = 0x0000_7B00_0001_0000;
        let logical_buf_b: u64 = 0x0000_7B00_0002_0000;
        graph.add_transient_alloc(logical_buf_a, bytes).unwrap();
        graph.add_transient_alloc(logical_buf_b, bytes).unwrap();

        let ka_s0 = pack_kernargs(
            &fn_vadd.metadata,
            &[
                &d_in0.to_le_bytes(),
                &d_in1.to_le_bytes(),
                &logical_buf_a.to_le_bytes(),
                &arg_n,
            ],
        )
        .unwrap();
        let ka_s1 = pack_kernargs(
            &fn_relu.metadata,
            &[
                &logical_buf_a.to_le_bytes(),
                &d_mid.to_le_bytes(),
                &arg_s0,
                &arg_n,
            ],
        )
        .unwrap();
        let ka_s3 = pack_kernargs(
            &fn_vadd.metadata,
            &[
                &logical_buf_b.to_le_bytes(),
                &d_in1.to_le_bytes(),
                &d_out_aliased.to_le_bytes(),
                &arg_n,
            ],
        )
        .unwrap();

        let s0 = graph
            .add_kernel_node(&fn_vadd, [2, 1, 1], [128, 1, 1], 0, ka_s0, &[])
            .unwrap();
        let s1 = graph
            .add_kernel_node(&fn_relu, [4, 1, 1], [64, 1, 1], 0, ka_s1, &[s0])
            .unwrap();
        let s2 = graph
            .add_memcpy_dtod_node(logical_buf_b, d_mid, bytes, &[s1])
            .unwrap();
        let _s3 = graph
            .add_kernel_node(&fn_vadd, [2, 1, 1], [128, 1, 1], 0, ka_s3, &[s2])
            .unwrap();

        // Also test scalar unused warning prevention: use scale1 in planner unit verification below
        let _ = arg_s1;

        let exec = ctx.instantiate_graph_with_fusion(&graph, false).unwrap();
        assert_eq!(exec.step_count(), 4);
        let stats = exec.alias_stats();
        assert_eq!(stats.transient_buffers, 2);
        assert_eq!(stats.aliased_buffers, 1);
        assert_eq!(stats.logical_bytes, 2 * bytes);
        assert_eq!(stats.physical_bytes, bytes);
        assert!(
            stats.saved_bytes >= bytes,
            "saved_bytes={} must be >= buf_b_size={}",
            stats.saved_bytes,
            bytes
        );
        assert!(exec.transient_pool_ptr().is_some());

        ctx.launch_graph(&exec, None).unwrap();
        ctx.synchronize().unwrap();

        let mut out_aliased = vec![0u8; bytes];
        let mut out_ref = vec![0u8; bytes];
        ctx.copy_dtoh(&mut out_aliased, d_out_aliased).unwrap();
        ctx.copy_dtoh(&mut out_ref, d_out_ref).unwrap();
        assert_eq!(out_aliased, out_ref, "aliased graph output must be bit-exact");

        drop(exec);
        ctx.free(d_in0).unwrap();
        ctx.free(d_in1).unwrap();
        ctx.free(d_mid).unwrap();
        ctx.free(d_out_aliased).unwrap();
        ctx.free(d_out_ref).unwrap();
        ctx.unload_module(mod_vadd).unwrap();
        ctx.unload_module(mod_relu).unwrap();
    }

    #[test]
    fn planner_handles_heterogeneous_overlapping_intervals_interior_ptrs_and_disable_mode() {
        // buf_0: 2048B live [0, 1]
        // buf_1: 2048B live [0, 1] (co-live with buf_0 -> cannot alias with buf_0!)
        // buf_2: 4096B live [2, 3] (reuses BOTH buf_0 and buf_1 in a single 4096B physical block!)
        let intervals = [
            LivenessInterval {
                logical_ptr: 0x10000,
                size: 2048,
                span: Some((0, 1)),
            },
            LivenessInterval {
                logical_ptr: 0x20000,
                size: 2048,
                span: Some((0, 1)),
            },
            LivenessInterval {
                logical_ptr: 0x30000,
                size: 4096,
                span: Some((2, 3)),
            },
        ];

        let plan_on = plan_activation_aliasing(&intervals, true);
        assert_eq!(plan_on.stats.transient_buffers, 3);
        assert_eq!(plan_on.stats.aliased_buffers, 2);
        assert_eq!(plan_on.stats.logical_bytes, 8192);
        assert_eq!(plan_on.stats.physical_bytes, 4096);
        assert_eq!(plan_on.stats.saved_bytes, 4096);
        let off0 = plan_on.placements[0].physical_offset.unwrap();
        let off1 = plan_on.placements[1].physical_offset.unwrap();
        let off2 = plan_on.placements[2].physical_offset.unwrap();
        assert_eq!(off0 % ALIAS_ALIGNMENT, 0);
        assert_eq!(off1 % ALIAS_ALIGNMENT, 0);
        assert_eq!(off2, 0);
        // Co-live buf_0 and buf_1 must be disjoint!
        assert!(off0 + 2048 <= off1 || off1 + 2048 <= off0);

        let plan_off = plan_activation_aliasing(&intervals, false);
        assert_eq!(plan_off.stats.aliased_buffers, 0);
        assert_eq!(plan_off.stats.saved_bytes, 0);
        assert_eq!(plan_off.stats.physical_bytes, 8192);

        // End-to-end graph execution with interior transient offset (`buf + 128`) and Memset/Memcpy
        let rt = Runtime::with_backend(Arc::new(MockBackend::with_isa(IsaTarget::Gfx1100)));
        let ctx = rt.create_context(0).unwrap();
        let mod_vadd = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let fn_vadd = mod_vadd.get_function("vector_add").unwrap();

        let n = 32u32;
        let half_bytes = (n as usize) * 4; // 128 bytes
        let full_bytes = half_bytes * 2; // 256 bytes
        let mut graph = ExecutionGraph::new();
        let t_buf = graph.alloc_transient(full_bytes).unwrap();
        let mut h_out = vec![0u8; half_bytes];

        let s0 = graph.add_memset_d8_node(t_buf, 0, full_bytes, &[]).unwrap();
        let ones: Vec<u8> = (0..n).flat_map(|i| ((i as f32) + 1.0).to_le_bytes()).collect();
        let twos: Vec<u8> = (0..n).flat_map(|i| ((i as f32) * 2.0).to_le_bytes()).collect();
        let s1 = graph.add_memcpy_htod_node(t_buf, ones, &[s0]).unwrap();
        let s2 = graph
            .add_memcpy_htod_node(t_buf + (half_bytes as u64), twos, &[s1])
            .unwrap();
        let d_res = graph.alloc_transient(half_bytes).unwrap();
        let ka = pack_kernargs(
            &fn_vadd.metadata,
            &[
                &t_buf.to_le_bytes(),
                &(t_buf + half_bytes as u64).to_le_bytes(),
                &d_res.to_le_bytes(),
                &n.to_le_bytes(),
            ],
        )
        .unwrap();
        let s3 = graph
            .add_kernel_node(&fn_vadd, [1, 1, 1], [32, 1, 1], 0, ka, &[s2])
            .unwrap();
        graph
            .add_memcpy_dtoh_node(h_out.as_mut_ptr() as usize, d_res, half_bytes, &[s3])
            .unwrap();

        let exec = ctx.instantiate_graph(&graph).unwrap();
        ctx.launch_graph(&exec, None).unwrap();
        ctx.synchronize().unwrap();
        for (i, chunk) in h_out.chunks_exact(4).enumerate() {
            let got = f32::from_le_bytes(chunk.try_into().unwrap());
            let exp = ((i as f32) + 1.0) + ((i as f32) * 2.0);
            assert_eq!(got.to_bits(), exp.to_bits());
        }
        ctx.unload_module(mod_vadd).unwrap();
    }

    #[test]
    fn lazy_multi_kernel_ptx_module_compiles_requested_kernel_only_and_unloads_cleanly() {
        let rt = Runtime::with_backend(Arc::new(MockBackend::with_isa(IsaTarget::Gfx942)));
        let ctx = rt.create_context(0).unwrap();

        let mut ptx = String::from(".version 7.8\n.target sm_80\n.address_size 64\n");
        for idx in 0..10 {
            ptx.push_str(&format!(
                ".visible .entry scale_{idx}(.param .u64 p_out, .param .u32 p_val) {{\n\
                 \t.reg .u64 %rd<2>;\n\
                 \t.reg .u32 %r<3>;\n\
                 \tld.param.u64 %rd0, [p_out];\n\
                 \tld.param.u32 %r0, [p_val];\n\
                 \tadd.u32 %r1, %r0, {idx};\n\
                 \tst.global.u32 [%rd0], %r1;\n\
                 \tret;\n\
                 }}\n"
            ));
        }

        let module = ctx.load_module(ptx.as_bytes()).unwrap();
        assert_eq!(module.code_object.0, 0);
        assert!(module.kernels.is_empty());

        let f7 = module.get_function("scale_7").unwrap();
        let d_out = ctx.alloc(4).unwrap();
        let val = 100u32;
        ctx.launch_kernel(
            &f7,
            [1, 1, 1],
            [1, 1, 1],
            0,
            None,
            &[&d_out.to_le_bytes(), &val.to_le_bytes()],
        )
        .unwrap();
        let mut out = [0u8; 4];
        ctx.copy_dtoh(&mut out, d_out).unwrap();
        assert_eq!(u32::from_le_bytes(out), 107);
        assert!(module.get_function("nonexistent_kernel").is_err());

        ctx.free(d_out).unwrap();
        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn batched_single_doorbell_graph_and_gpu_memops_execute_bit_exact() {
        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx942));
        let rt = Runtime::with_backend(Arc::clone(&mock) as Arc<dyn amda_hal::DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();

        let module = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let func = module.get_function("vector_add").unwrap();

        let n = 64u32;
        let bytes = (n as usize) * 4;
        let d_a = ctx.alloc(bytes).unwrap();
        let d_b = ctx.alloc(bytes).unwrap();
        let d_tmp = ctx.alloc(bytes).unwrap();
        let d_cpy = ctx.alloc(bytes).unwrap();
        let d_out = ctx.alloc(bytes).unwrap();

        // Fill `d_a` = 1.0 (0x3F80_0000) via MemsetD32, `d_b` = 0 via MemsetD8, then:
        //   d_tmp = d_a + d_b (1.0)
        //   d_cpy <- d_tmp (16B-aligned GPU DtoD)
        //   d_out = d_cpy + d_a (2.0)
        //   d_out+4..bytes-4 also exercise 4B-aligned GPU DtoD.
        let mut graph = ExecutionGraph::new();
        graph.set_force_gpu_memops(true);
        let m0 = graph
            .add_memset_d32_node(d_a, 1.0f32.to_bits(), n as usize, &[])
            .unwrap();
        let m1 = graph.add_memset_d8_node(d_b, 0, bytes, &[m0]).unwrap();
        let ka1 = pack_kernargs(
            &func.metadata,
            &[
                &d_a.to_le_bytes(),
                &d_b.to_le_bytes(),
                &d_tmp.to_le_bytes(),
                &n.to_le_bytes(),
            ],
        )
        .unwrap();
        let k1 = graph
            .add_kernel_node(&func, [1, 1, 1], [64, 1, 1], 0, ka1, &[m1])
            .unwrap();
        let c1 = graph
            .add_memcpy_dtod_node(d_cpy, d_tmp, bytes, &[k1])
            .unwrap();
        // Exercise the 4B-aligned (`amda_dtod_u32`) path on an interior +4 offset of 8 bytes.
        let c2 = graph
            .add_memcpy_dtod_node(d_cpy + 4, d_tmp + 4, 8, &[c1])
            .unwrap();
        let ka2 = pack_kernargs(
            &func.metadata,
            &[
                &d_cpy.to_le_bytes(),
                &d_a.to_le_bytes(),
                &d_out.to_le_bytes(),
                &n.to_le_bytes(),
            ],
        )
        .unwrap();
        graph
            .add_kernel_node(&func, [1, 1, 1], [64, 1, 1], 0, ka2, &[c2])
            .unwrap();

        let exec = ctx.instantiate_graph_with_fusion(&graph, false).unwrap();
        assert_eq!(exec.step_count(), 6);

        let before = mock.stats();
        ctx.launch_graph(&exec, None).unwrap();
        let after_launch = mock.stats();
        // All 6 AQL packets (MemsetD32 + MemsetD8 + Kernel + DtoD_v4 + DtoD_u32 + Kernel)
        // coalesce into one AQL batch and ring the queue doorbell exactly once!
        assert_eq!(after_launch.doorbell_rings - before.doorbell_rings, 1);
        assert_eq!(after_launch.packets_processed - before.packets_processed, 6);

        let mut raw = vec![0u8; bytes];
        ctx.copy_dtoh(&mut raw, d_out).unwrap();
        for (idx, chunk) in raw.chunks_exact(4).enumerate() {
            let v = f32::from_le_bytes(chunk.try_into().unwrap());
            assert!((v - 2.0).abs() < 1e-6, "idx {idx}: got {v}");
        }

        ctx.free(d_a).unwrap();
        ctx.free(d_b).unwrap();
        ctx.free(d_tmp).unwrap();
        ctx.free(d_cpy).unwrap();
        ctx.free(d_out).unwrap();
        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn gemm_epilogue_bias_relu_graph_fusion_eliminates_intermediate_buffer_and_matches_unfused() {
        const GEMM_PRODUCER_PTX: &str = r#"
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
            ) {
                .reg .pred %p<4>;
                .reg .f32 %f<8>;
                .reg .b32 %r<20>;
                .reg .b64 %rd<20>;

                mov.u32 %r10, %ctaid.x;
                mov.u32 %r11, %ntid.x;
                mov.u32 %r12, %tid.x;
                mad.lo.u32 %r1, %r10, %r11, %r12;
                mov.u32 %r10, %ctaid.y;
                mov.u32 %r11, %ntid.y;
                mov.u32 %r12, %tid.y;
                mad.lo.u32 %r2, %r10, %r11, %r12;
                ld.param.u32 %r3, [m];
                ld.param.u32 %r4, [n];
                ld.param.u32 %r5, [k];
                setp.ge.u32 %p1, %r1, %r3;
                @%p1 bra $L_DONE;
                setp.ge.u32 %p1, %r2, %r4;
                @%p1 bra $L_DONE;

                ld.param.u64 %rd1, [A_ptr];
                ld.param.u64 %rd2, [B_ptr];
                ld.param.u64 %rd3, [C_ptr];
                cvta.to.global.u64 %rd1, %rd1;
                cvta.to.global.u64 %rd2, %rd2;
                cvta.to.global.u64 %rd3, %rd3;
                ld.param.u32 %r6, [lda];
                ld.param.u32 %r7, [ldb];
                ld.param.u32 %r8, [ldc];
                ld.param.f32 %f1, [alpha];

                mov.f32 %f4, 0f00000000;
                mov.u32 %r9, 0;
            $L_LOOP:
                setp.ge.u32 %p2, %r9, %r5;
                @%p2 bra $L_ST;
                mul.wide.u32 %rd10, %r9, %r6;
                cvt.u64.u32 %rd11, %r1;
                add.u64 %rd10, %rd10, %rd11;
                shl.b64 %rd10, %rd10, 2;
                add.u64 %rd10, %rd1, %rd10;
                ld.global.f32 %f2, [%rd10];

                mul.wide.u32 %rd12, %r2, %r7;
                cvt.u64.u32 %rd13, %r9;
                add.u64 %rd12, %rd12, %rd13;
                shl.b64 %rd12, %rd12, 2;
                add.u64 %rd12, %rd2, %rd12;
                ld.global.f32 %f3, [%rd12];

                fma.rn.f32 %f4, %f2, %f3, %f4;
                add.u32 %r9, %r9, 1;
                bra $L_LOOP;
            $L_ST:
                mul.f32 %f4, %f4, %f1;
                mul.wide.u32 %rd14, %r2, %r8;
                cvt.u64.u32 %rd15, %r1;
                add.u64 %rd14, %rd14, %rd15;
                shl.b64 %rd14, %rd14, 2;
                add.u64 %rd14, %rd3, %rd14;
                st.global.f32 [%rd14], %f4;
            $L_DONE:
                ret;
            }
        "#;

        const BIAS_RELU_2D_PTX: &str = r#"
            .version 7.8
            .target sm_80
            .address_size 64
            .visible .entry bias_relu_2d(
                .param .u64 in_ptr,
                .param .u64 bias_ptr,
                .param .u64 out_ptr,
                .param .u32 rows,
                .param .u32 cols
            ) {
                .reg .pred %p<3>;
                .reg .f32 %f<6>;
                .reg .b32 %r<16>;
                .reg .b64 %rd<16>;

                mov.u32 %r10, %ctaid.x;
                mov.u32 %r11, %ntid.x;
                mov.u32 %r12, %tid.x;
                mad.lo.u32 %r1, %r10, %r11, %r12;
                mov.u32 %r10, %ctaid.y;
                mov.u32 %r11, %ntid.y;
                mov.u32 %r12, %tid.y;
                mad.lo.u32 %r2, %r10, %r11, %r12;
                ld.param.u32 %r3, [rows];
                ld.param.u32 %r4, [cols];
                setp.ge.u32 %p1, %r1, %r3;
                @%p1 bra $L_END;
                setp.ge.u32 %p1, %r2, %r4;
                @%p1 bra $L_END;

                ld.param.u64 %rd1, [in_ptr];
                ld.param.u64 %rd2, [bias_ptr];
                ld.param.u64 %rd3, [out_ptr];
                cvta.to.global.u64 %rd1, %rd1;
                cvta.to.global.u64 %rd2, %rd2;
                cvta.to.global.u64 %rd3, %rd3;

                mul.wide.u32 %rd4, %r2, %r3;
                cvt.u64.u32 %rd5, %r1;
                add.u64 %rd4, %rd4, %rd5;
                shl.b64 %rd4, %rd4, 2;

                add.u64 %rd6, %rd1, %rd4;
                ld.global.f32 %f1, [%rd6];

                shl.b64 %rd7, %rd5, 2;
                add.u64 %rd7, %rd2, %rd7;
                ld.global.f32 %f2, [%rd7];

                add.f32 %f3, %f1, %f2;
                max.f32 %f4, %f3, 0f00000000;

                add.u64 %rd8, %rd3, %rd4;
                st.global.f32 [%rd8], %f4;
            $L_END:
                ret;
            }
        "#;

        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx942));
        let rt = Runtime::with_backend(Arc::clone(&mock) as Arc<dyn amda_hal::DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();

        let mod_gemm = ctx.load_module(GEMM_PRODUCER_PTX.as_bytes()).unwrap();
        let fn_gemm = mod_gemm.get_function("amda_gemm_f32").unwrap();
        let mod_epi = ctx.load_module(BIAS_RELU_2D_PTX.as_bytes()).unwrap();
        let fn_epi = mod_epi.get_function("bias_relu_2d").unwrap();

        let m = 12u32;
        let n = 10u32;
        let k = 8u32;
        let a_bytes = (m * k * 4) as usize;
        let b_bytes = (k * n * 4) as usize;
        let c_bytes = (m * n * 4) as usize;
        let bias_bytes = (m * 4) as usize;

        let d_a = ctx.alloc(a_bytes).unwrap();
        let d_b = ctx.alloc(b_bytes).unwrap();
        let d_bias = ctx.alloc(bias_bytes).unwrap();
        let d_out_fused = ctx.alloc(c_bytes).unwrap();
        let d_out_ref = ctx.alloc(c_bytes).unwrap();

        let h_a: Vec<u8> = (0..(m * k))
            .flat_map(|i| ((((i * 7 + 3) % 19) as f32 - 9.0) * 0.25).to_le_bytes())
            .collect();
        let h_b: Vec<u8> = (0..(k * n))
            .flat_map(|i| ((((i * 11 + 5) % 17) as f32 - 8.0) * 0.25).to_le_bytes())
            .collect();
        let h_bias: Vec<u8> = (0..m)
            .flat_map(|i| (((i as f32) - 5.5) * 0.5).to_le_bytes())
            .collect();
        ctx.copy_htod(d_a, &h_a).unwrap();
        ctx.copy_htod(d_b, &h_b).unwrap();
        ctx.copy_htod(d_bias, &h_bias).unwrap();

        let build_graph = |d_out: u64| -> ExecutionGraph {
            let mut g = ExecutionGraph::new();
            let d_tmp = g.alloc_transient(c_bytes).unwrap();
            let zero_u64 = 0u64.to_le_bytes();
            let zero_u32 = 0u32.to_le_bytes();
            let alpha = 1.25f32.to_le_bytes();
            let beta = 0.0f32.to_le_bytes();
            let ka_gemm = pack_kernargs(
                &fn_gemm.metadata,
                &[
                    &d_a.to_le_bytes(),
                    &d_b.to_le_bytes(),
                    &d_tmp.to_le_bytes(),
                    &m.to_le_bytes(),
                    &n.to_le_bytes(),
                    &k.to_le_bytes(),
                    &m.to_le_bytes(),
                    &k.to_le_bytes(),
                    &m.to_le_bytes(),
                    &zero_u64,
                    &zero_u64,
                    &zero_u64,
                    &zero_u32,
                    &zero_u32,
                    &alpha,
                    &beta,
                ],
            )
            .unwrap();
            let ka_epi = pack_kernargs(
                &fn_epi.metadata,
                &[
                    &d_tmp.to_le_bytes(),
                    &d_bias.to_le_bytes(),
                    &d_out.to_le_bytes(),
                    &m.to_le_bytes(),
                    &n.to_le_bytes(),
                ],
            )
            .unwrap();
            let n0 = g
                .add_kernel_node(&fn_gemm, [1, 1, 1], [16, 16, 1], 0, ka_gemm, &[])
                .unwrap();
            g.add_kernel_node(&fn_epi, [1, 1, 1], [16, 16, 1], 0, ka_epi, &[n0])
                .unwrap();
            g
        };

        let g_ref = build_graph(d_out_ref);
        let exec_ref = ctx.instantiate_graph_with_fusion(&g_ref, false).unwrap();
        assert_eq!(exec_ref.fused_pairs(), 0);
        assert!(exec_ref.alias_stats().physical_bytes > 0);
        ctx.launch_graph(&exec_ref, None).unwrap();
        ctx.synchronize().unwrap();

        let g_fused = build_graph(d_out_fused);
        let exec_fused = ctx.instantiate_graph_with_fusion(&g_fused, true).unwrap();
        assert_eq!(exec_fused.fused_pairs(), 1);
        assert_eq!(exec_fused.step_count(), 1);
        // Transient intermediate matrix `d_tmp` is completely eliminated (0 physical VRAM bytes!).
        assert_eq!(exec_fused.alias_stats().physical_bytes, 0);

        let before = mock.stats();
        ctx.launch_graph(&exec_fused, None).unwrap();
        ctx.synchronize().unwrap();
        let after = mock.stats();
        // Single fused kernel dispatch instead of two!
        assert_eq!(after.kernels_dispatched - before.kernels_dispatched, 1);

        let mut out_ref = vec![0u8; c_bytes];
        let mut out_fused = vec![0u8; c_bytes];
        ctx.copy_dtoh(&mut out_ref, d_out_ref).unwrap();
        ctx.copy_dtoh(&mut out_fused, d_out_fused).unwrap();
        assert_eq!(out_fused, out_ref, "fused GEMM+Bias+ReLU output must match unfused bit-for-bit");

        drop(exec_ref);
        drop(exec_fused);
        for p in [d_a, d_b, d_bias, d_out_fused, d_out_ref] {
            ctx.free(p).unwrap();
        }
        ctx.unload_module(mod_gemm).unwrap();
        ctx.unload_module(mod_epi).unwrap();
    }

    #[test]
    fn m6_userptr_ring_inplace_graph_update_concurrent_siblings_and_agent_fences() {
        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx942));
        let rt = Runtime::with_backend(Arc::clone(&mock) as Arc<dyn amda_hal::DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();

        let mod_vadd = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let fn_vadd = mod_vadd.get_function("vector_add").unwrap();
        let mod_relu = ctx.load_module(RELU_SCALE_PTX.as_bytes()).unwrap();
        let fn_relu = mod_relu.get_function("relu_scale").unwrap();

        let n = 64u32;
        let bytes = (n as usize) * 4;
        let d_a = ctx.alloc(bytes).unwrap();
        let d_b = ctx.alloc(bytes).unwrap();
        let d_x = ctx.alloc(bytes).unwrap();
        let d_s0 = ctx.alloc(bytes).unwrap();
        let d_s1 = ctx.alloc(bytes).unwrap();
        let d_s2 = ctx.alloc(bytes).unwrap();
        let d_final = ctx.alloc(bytes).unwrap();

        let ha: Vec<u8> = (0..n).flat_map(|i| ((i as f32) + 1.0).to_le_bytes()).collect();
        let hb: Vec<u8> = (0..n).flat_map(|i| ((i as f32) * 0.5).to_le_bytes()).collect();
        ctx.copy_htod(d_a, &ha).unwrap();
        ctx.copy_htod(d_b, &hb).unwrap();

        let build_dag = |scale0: f32, scale1: f32, scale2: f32, out1_ptr: u64| {
            let mut g = ExecutionGraph::new();
            let n_b = n.to_le_bytes();
            // P: d_x = d_a + d_b
            let ka_p = pack_kernargs(
                &fn_vadd.metadata,
                &[&d_a.to_le_bytes(), &d_b.to_le_bytes(), &d_x.to_le_bytes(), &n_b],
            )
            .unwrap();
            let p_idx = g.add_kernel_node(&fn_vadd, [1, 1, 1], [64, 1, 1], 0, ka_p, &[]).unwrap();
            // 3 independent siblings reading `d_x` (readonly) into `d_s0`, `out1_ptr`, `d_s2`
            let ka_0 = pack_kernargs(
                &fn_relu.metadata,
                &[&d_x.to_le_bytes(), &d_s0.to_le_bytes(), &scale0.to_le_bytes(), &n_b],
            )
            .unwrap();
            let s0_idx = g.add_kernel_node(&fn_relu, [1, 1, 1], [64, 1, 1], 0, ka_0, &[p_idx]).unwrap();
            let ka_1 = pack_kernargs(
                &fn_relu.metadata,
                &[&d_x.to_le_bytes(), &out1_ptr.to_le_bytes(), &scale1.to_le_bytes(), &n_b],
            )
            .unwrap();
            let s1_idx = g.add_kernel_node(&fn_relu, [1, 1, 1], [64, 1, 1], 0, ka_1, &[s0_idx]).unwrap();
            let ka_2 = pack_kernargs(
                &fn_relu.metadata,
                &[&d_x.to_le_bytes(), &d_s2.to_le_bytes(), &scale2.to_le_bytes(), &n_b],
            )
            .unwrap();
            let s2_idx = g.add_kernel_node(&fn_relu, [1, 1, 1], [64, 1, 1], 0, ka_2, &[s1_idx]).unwrap();
            // Merger M: d_final = d_s0 + d_s2 (depends on S0 and S2 -> requires barrier = true!)
            let ka_m = pack_kernargs(
                &fn_vadd.metadata,
                &[&d_s0.to_le_bytes(), &d_s2.to_le_bytes(), &d_final.to_le_bytes(), &n_b],
            )
            .unwrap();
            g.add_kernel_node(&fn_vadd, [1, 1, 1], [64, 1, 1], 0, ka_m, &[s2_idx]).unwrap();
            g
        };

        // Disable elementwise fusion so all 5 dispatches remain distinct packets for concurrency/ring verification.
        // Opt into the unified-memory `USERPTR` kernarg ring (`AMDA_GRAPH_USERPTR_KERNARGS=1`) for this test.
        let g0 = build_dag(1.0, 2.0, 3.0, d_s1);
        let prev_userptr = std::env::var_os("AMDA_GRAPH_USERPTR_KERNARGS");
        std::env::set_var("AMDA_GRAPH_USERPTR_KERNARGS", "1");
        let exec_res = ctx.instantiate_graph_with_fusion(&g0, false);
        match prev_userptr {
            Some(v) => std::env::set_var("AMDA_GRAPH_USERPTR_KERNARGS", v),
            None => std::env::remove_var("AMDA_GRAPH_USERPTR_KERNARGS"),
        }
        let exec = exec_res.unwrap();
        assert_eq!(exec.step_count(), 5);
        assert!(exec.is_userptr_kernarg_ring());
        // S1 and S2 are independent of S0, so exactly 2 packets have `barrier = false`!
        assert_eq!(exec.concurrent_packet_count(), 2);
        // Internal GPU-to-GPU transitions use `FenceScope::Agent`!
        assert!(exec.agent_fence_packet_count() >= 4);

        let htod_before = mock.stats().bytes_copied_htod;
        // Rotate across all 4 ring slots twice (including back-to-back async updates without sync).
        for iter in 1..=7u32 {
            let s0 = iter as f32;
            let s2 = (iter as f32) * 2.5;
            let g_next = build_dag(s0, 4.0, s2, d_s1);
            assert!(ctx.try_update_graph_in_place(&exec, &g_next).unwrap());
            ctx.launch_graph(&exec, None).unwrap();
            if iter % 3 == 0 {
                ctx.synchronize().unwrap();
            }
        }
        ctx.synchronize().unwrap();
        assert_eq!(exec.in_place_update_count(), 7);
        assert_eq!(
            mock.stats().bytes_copied_htod,
            htod_before,
            "USERPTR 4-slot ring updates must perform zero copy_htod transfers"
        );

        let mut out_final = vec![0u8; bytes];
        ctx.copy_dtoh(&mut out_final, d_final).unwrap();
        for i in 0..n as usize {
            let x = (i as f32 + 1.0) + (i as f32 * 0.5);
            let want = x * 7.0 + x * (7.0 * 2.5);
            let got = f32::from_le_bytes(out_final[i * 4..i * 4 + 4].try_into().unwrap());
            assert!((got - want).abs() < 1e-4, "idx {i}: got {got}, want {want}");
        }

        // Dynamically alias `out1_ptr = d_s0` (WAW conflict between S0 and S1!):
        // `try_update_graph_in_place` must dynamically insert a barrier on S1 (`concurrent` drops 2 -> 1)!
        let g_aliased = build_dag(2.0, 5.0, 3.0, d_s0);
        assert!(ctx.try_update_graph_in_place(&exec, &g_aliased).unwrap());
        assert_eq!(exec.in_place_update_count(), 8);
        assert_eq!(
            exec.concurrent_packet_count(),
            1,
            "WAW alias between S0 and S1 must dynamically restore barrier = true on S1"
        );

        drop(exec);
        for p in [d_a, d_b, d_x, d_s0, d_s1, d_s2, d_final] {
            ctx.free(p).unwrap();
        }
        ctx.unload_module(mod_vadd).unwrap();
        ctx.unload_module(mod_relu).unwrap();
    }

    #[test]
    fn m6_ggml_mmvq_interception_and_qkv3_horizontal_graph_fusion() {
        use amda_elf::{parse_hsaco, KernelMetadata};
        use amda_hal::{
            AqlPacketType, CodeObjectId, DeviceBackend, DeviceInfo, HalError, KernelDispatchPacket,
            KernelHandle, QueueId, SignalId,
        };
        use std::collections::HashMap;
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::Mutex;

        struct NativeAwareRecordingBackend {
            inner: Arc<MockBackend>,
            next_id: AtomicU64,
            native_objs: Mutex<HashMap<u64, Vec<(u64, KernelMetadata)>>>,
            native_kernels: Mutex<HashMap<u64, KernelMetadata>>,
            dispatched: Mutex<Vec<(String, u32, u16)>>,
        }

        impl DeviceBackend for NativeAwareRecordingBackend {
            fn devices(&self) -> &[DeviceInfo] {
                self.inner.devices()
            }
            fn alloc_vram(&self, d: usize, sz: usize, al: usize) -> Result<u64, HalError> {
                self.inner.alloc_vram(d, sz, al)
            }
            fn free_vram(&self, d: usize, ptr: u64) -> Result<(), HalError> {
                self.inner.free_vram(d, ptr)
            }
            fn register_userptr(&self, d: usize, p: *mut u8, sz: usize) -> Result<u64, HalError> {
                self.inner.register_userptr(d, p, sz)
            }
            fn unregister_userptr(&self, d: usize, gp: u64) -> Result<(), HalError> {
                self.inner.unregister_userptr(d, gp)
            }
            fn copy_htod(&self, d: usize, dst: u64, src: &[u8]) -> Result<(), HalError> {
                self.inner.copy_htod(d, dst, src)
            }
            fn copy_dtoh(&self, d: usize, dst: &mut [u8], src: u64) -> Result<(), HalError> {
                self.inner.copy_dtoh(d, dst, src)
            }
            fn copy_dtod(&self, d: usize, dst: u64, src: u64, len: usize) -> Result<(), HalError> {
                self.inner.copy_dtod(d, dst, src, len)
            }
            fn create_queue(&self, d: usize, sz: usize) -> Result<QueueId, HalError> {
                self.inner.create_queue(d, sz)
            }
            fn destroy_queue(&self, q: QueueId) -> Result<(), HalError> {
                self.inner.destroy_queue(q)
            }
            fn create_signal(&self, init: i64) -> Result<SignalId, HalError> {
                self.inner.create_signal(init)
            }
            fn destroy_signal(&self, s: SignalId) -> Result<(), HalError> {
                self.inner.destroy_signal(s)
            }
            fn signal_load(&self, s: SignalId) -> Result<i64, HalError> {
                self.inner.signal_load(s)
            }
            fn signal_store(&self, s: SignalId, v: i64) -> Result<(), HalError> {
                self.inner.signal_store(s, v)
            }
            fn signal_wait(&self, s: SignalId, exp: i64) -> Result<(), HalError> {
                self.inner.signal_wait(s, exp)
            }
            fn load_code_object(&self, d: usize, hsaco: &[u8]) -> Result<CodeObjectId, HalError> {
                let parsed = parse_hsaco(hsaco).map_err(|e| HalError::InvalidCodeObject(e.to_string()))?;
                if parsed.amda_ir_payload.is_some() {
                    return self.inner.load_code_object(d, hsaco);
                }
                let oid = self.next_id.fetch_add(1, Ordering::Relaxed);
                let mut list = Vec::with_capacity(parsed.kernels.len());
                let mut nk = self.native_kernels.lock().unwrap();
                for km in parsed.kernels {
                    let kid = self.next_id.fetch_add(1, Ordering::Relaxed);
                    nk.insert(kid, km.clone());
                    list.push((kid, km));
                }
                self.native_objs.lock().unwrap().insert(oid, list);
                Ok(CodeObjectId(oid))
            }
            fn unload_code_object(&self, obj: CodeObjectId) -> Result<(), HalError> {
                if let Some(list) = self.native_objs.lock().unwrap().remove(&obj.0) {
                    let mut nk = self.native_kernels.lock().unwrap();
                    for (kid, _) in list {
                        nk.remove(&kid);
                    }
                    return Ok(());
                }
                self.inner.unload_code_object(obj)
            }
            fn get_kernel(&self, obj: CodeObjectId, name: &str) -> Result<(KernelHandle, KernelMetadata), HalError> {
                if let Some(list) = self.native_objs.lock().unwrap().get(&obj.0) {
                    for (kid, km) in list {
                        if km.name == name {
                            return Ok((KernelHandle(*kid), km.clone()));
                        }
                    }
                    return Err(HalError::KernelNotFound(name.to_owned()));
                }
                self.inner.get_kernel(obj, name)
            }
            fn submit_aql_packet(&self, q: QueueId, pkt_bytes: &[u8; 64]) -> Result<(), HalError> {
                let (pt, _, _, _) =
                    amda_hal::decode_aql_header(u16::from_le_bytes([pkt_bytes[0], pkt_bytes[1]]));
                if pt == AqlPacketType::KernelDispatch as u8 {
                    let pkt = KernelDispatchPacket::from_bytes(pkt_bytes);
                    if let Some(km) = self.native_kernels.lock().unwrap().get(&pkt.kernel_object) {
                        self.dispatched.lock().unwrap().push((
                            km.name.clone(),
                            pkt.grid_size_x,
                            pkt.workgroup_size_x,
                        ));
                        if pkt.completion_signal != 0 {
                            self.signal_store(SignalId(pkt.completion_signal), 0)?;
                        }
                        return Ok(());
                    }
                }
                self.inner.submit_aql_packet(q, pkt_bytes)
            }
        }

        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx942));
        let rec = Arc::new(NativeAwareRecordingBackend {
            inner: mock,
            next_id: AtomicU64::new(0x9000_0000),
            native_objs: Mutex::new(HashMap::new()),
            native_kernels: Mutex::new(HashMap::new()),
            dispatched: Mutex::new(Vec::new()),
        });
        let rt = Runtime::with_backend(Arc::clone(&rec) as Arc<dyn DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();
        ctx.set_force_mmq_fastpath(true);
        ctx.set_force_mmvq_fastpath(true);

        // Minimal 19-arg `llama.cpp` master `mul_mat_vec_q<Q4_0, 1, true, false, false>` PTX stub
        let mmvq_name = "_Z13mul_mat_vec_qIL9ggml_type2ELi1ELb1ELb0ELb0EEvPKvS1_PKi31ggml_cuda_mm_fusion_args_devicePfjjjj";
        let mmvq_ptx = format!(
            ".version 8.0\n.target sm_80\n.address_size 64\n\
             .visible .entry {mmvq_name}(\n\
               .param .u64 p0, .param .u64 p1, .param .u64 p2,\n\
               .param .align 8 .b8 p3[80], .param .u64 p4, .param .u32 p5,\n\
               .param .align 4 .b8 p6[12], .param .u32 p7, .param .u32 p8, .param .u32 p9,\n\
               .param .align 4 .b8 p10[12], .param .u32 p11, .param .u32 p12, .param .u32 p13,\n\
               .param .align 4 .b8 p14[12], .param .u32 p15, .param .u32 p16, .param .u32 p17,\n\
               .param .u32 p18\n\
             ) {{ ret; }}\n"
        );
        let module = ctx.load_module(mmvq_ptx.as_bytes()).unwrap();
        let func = module.get_function(mmvq_name).unwrap();
        assert!(func.mmvq_symbol.is_some());

        let make_v2_ka = |vx: u64, vy: u64, dst: u64, bias: u64, gate: u64, ncols: u32, nrows: u32| {
            let mut fus = [0u8; 80];
            fus[0..8].copy_from_slice(&bias.to_le_bytes());
            fus[8..16].copy_from_slice(&gate.to_le_bytes());
            fus[40..44].copy_from_slice(&2u32.to_le_bytes()); // SWIGLU
            let mut u3_one = [0u8; 12];
            u3_one[8..12].copy_from_slice(&1u32.to_le_bytes());
            let srow = ncols / 32;
            let zero = 0u32.to_le_bytes();
            let zero64 = 0u64.to_le_bytes();
            pack_kernargs(
                &func.metadata,
                &[
                    &vx.to_le_bytes(),
                    &vy.to_le_bytes(),
                    &zero64,
                    &fus,
                    &dst.to_le_bytes(),
                    &ncols.to_le_bytes(),
                    &u3_one,
                    &srow.to_le_bytes(),
                    &srow.to_le_bytes(),
                    &nrows.to_le_bytes(),
                    &u3_one,
                    &zero,
                    &zero,
                    &zero,
                    &u3_one,
                    &zero,
                    &zero,
                    &zero,
                    &zero,
                ],
            )
            .unwrap()
        };

        // Qwen2.5-0.5B layer shape (`K = 896` -> `w64` zero-LDS Wave64 fastpath):
        // Q (`896x896`) + K (`128x896`) + V (`128x896`) + FFN_Up_Gate_SwiGLU (`4864x896`)
        let build_layer = |vy_addr: u64| {
            let mut g = ExecutionGraph::new();
            let ka_q = make_v2_ka(0x100_0000, vy_addr, 0x500_0000, 0x600_0000, 0, 896, 896);
            let ka_k = make_v2_ka(0x200_0000, vy_addr, 0x510_0000, 0x610_0000, 0, 896, 128);
            let ka_v = make_v2_ka(0x300_0000, vy_addr, 0x520_0000, 0x620_0000, 0, 896, 128);
            let ka_ffn =
                make_v2_ka(0x400_0000, 0x800_0000, 0x530_0000, 0, 0x480_0000, 896, 4864);
            let n0 = g.add_kernel_node(&func, [896, 1, 1], [32, 4, 1], 0, ka_q, &[]).unwrap();
            let n1 = g.add_kernel_node(&func, [128, 1, 1], [32, 4, 1], 0, ka_k, &[n0]).unwrap();
            let n2 = g.add_kernel_node(&func, [128, 1, 1], [32, 4, 1], 0, ka_v, &[n1]).unwrap();
            g.add_kernel_node(&func, [4864, 1, 1], [32, 4, 1], 0, ka_ffn, &[n2]).unwrap();
            g
        };

        let g1 = build_layer(0x700_0000);
        let exec = ctx.instantiate_graph(&g1).unwrap();
        assert_eq!(exec.fused_pairs(), 2, "Q + K + V must fuse 3->1 (2 fused pairs)");
        assert_eq!(exec.step_count(), 2, "4 layer projections must collapse to 2 native dispatches");

        // Update in place with a new activation pointer and replay!
        let g2 = build_layer(0x710_0000);
        assert!(ctx.try_update_graph_in_place(&exec, &g2).unwrap());
        assert_eq!(exec.in_place_update_count(), 1);
        ctx.launch_graph(&exec, None).unwrap();
        ctx.synchronize().unwrap();

        let dispatched = rec.dispatched.lock().unwrap().clone();
        assert_eq!(
            dispatched,
            vec![
                ("amda_ggml_mmvq_qkv3_w64_q4_0".to_owned(), (896 + 128 + 128) * 64, 64),
                ("amda_ggml_mmvq_w256_q4_0".to_owned(), (4864 / 4) * 128, 128),
            ]
        );

        drop(exec);
        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn m6_ggml_quantize_q8_1_and_interleaved_rope_qkv3_layer_fusion() {
        let _env_lock = Q8_1_FUSION_ENV_LOCK.lock().unwrap();
        let _g_w64_on = EnvVarGuard::set("AMDA_ENABLE_W64_Q8_1_FUSION", "1");
        let _g_w64_off = EnvVarGuard::remove("AMDA_DISABLE_W64_Q8_1_FUSION");
        use amda_elf::{parse_hsaco, KernelMetadata};
        use amda_hal::{
            AqlPacketType, CodeObjectId, DeviceBackend, DeviceInfo, HalError, KernelDispatchPacket,
            KernelHandle, QueueId, SignalId,
        };
        use std::collections::HashMap;
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::Mutex;

        struct RecordingBackend {
            inner: Arc<MockBackend>,
            next_id: AtomicU64,
            native_objs: Mutex<HashMap<u64, Vec<(u64, KernelMetadata)>>>,
            native_kernels: Mutex<HashMap<u64, KernelMetadata>>,
            dispatched: Mutex<Vec<(String, u64)>>,
        }

        impl DeviceBackend for RecordingBackend {
            fn devices(&self) -> &[DeviceInfo] {
                self.inner.devices()
            }
            fn alloc_vram(&self, d: usize, sz: usize, al: usize) -> Result<u64, HalError> {
                self.inner.alloc_vram(d, sz, al)
            }
            fn free_vram(&self, d: usize, ptr: u64) -> Result<(), HalError> {
                self.inner.free_vram(d, ptr)
            }
            fn register_userptr(&self, d: usize, p: *mut u8, sz: usize) -> Result<u64, HalError> {
                self.inner.register_userptr(d, p, sz)
            }
            fn unregister_userptr(&self, d: usize, gp: u64) -> Result<(), HalError> {
                self.inner.unregister_userptr(d, gp)
            }
            fn copy_htod(&self, d: usize, dst: u64, src: &[u8]) -> Result<(), HalError> {
                self.inner.copy_htod(d, dst, src)
            }
            fn copy_dtoh(&self, d: usize, dst: &mut [u8], src: u64) -> Result<(), HalError> {
                self.inner.copy_dtoh(d, dst, src)
            }
            fn copy_dtod(&self, d: usize, dst: u64, src: u64, len: usize) -> Result<(), HalError> {
                self.inner.copy_dtod(d, dst, src, len)
            }
            fn create_queue(&self, d: usize, sz: usize) -> Result<QueueId, HalError> {
                self.inner.create_queue(d, sz)
            }
            fn destroy_queue(&self, q: QueueId) -> Result<(), HalError> {
                self.inner.destroy_queue(q)
            }
            fn create_signal(&self, init: i64) -> Result<SignalId, HalError> {
                self.inner.create_signal(init)
            }
            fn destroy_signal(&self, s: SignalId) -> Result<(), HalError> {
                self.inner.destroy_signal(s)
            }
            fn signal_load(&self, s: SignalId) -> Result<i64, HalError> {
                self.inner.signal_load(s)
            }
            fn signal_store(&self, s: SignalId, v: i64) -> Result<(), HalError> {
                self.inner.signal_store(s, v)
            }
            fn signal_wait(&self, s: SignalId, exp: i64) -> Result<(), HalError> {
                self.inner.signal_wait(s, exp)
            }
            fn load_code_object(&self, d: usize, hsaco: &[u8]) -> Result<CodeObjectId, HalError> {
                let parsed =
                    parse_hsaco(hsaco).map_err(|e| HalError::InvalidCodeObject(e.to_string()))?;
                if parsed.amda_ir_payload.is_some() {
                    return self.inner.load_code_object(d, hsaco);
                }
                let oid = self.next_id.fetch_add(1, Ordering::Relaxed);
                let mut list = Vec::with_capacity(parsed.kernels.len());
                let mut nk = self.native_kernels.lock().unwrap();
                for km in parsed.kernels {
                    let kid = self.next_id.fetch_add(1, Ordering::Relaxed);
                    nk.insert(kid, km.clone());
                    list.push((kid, km));
                }
                self.native_objs.lock().unwrap().insert(oid, list);
                Ok(CodeObjectId(oid))
            }
            fn unload_code_object(&self, obj: CodeObjectId) -> Result<(), HalError> {
                if let Some(list) = self.native_objs.lock().unwrap().remove(&obj.0) {
                    let mut nk = self.native_kernels.lock().unwrap();
                    for (kid, _) in list {
                        nk.remove(&kid);
                    }
                    return Ok(());
                }
                self.inner.unload_code_object(obj)
            }
            fn get_kernel(
                &self,
                obj: CodeObjectId,
                name: &str,
            ) -> Result<(KernelHandle, KernelMetadata), HalError> {
                if let Some(list) = self.native_objs.lock().unwrap().get(&obj.0) {
                    for (kid, km) in list {
                        if km.name == name {
                            return Ok((KernelHandle(*kid), km.clone()));
                        }
                    }
                    return Err(HalError::KernelNotFound(name.to_owned()));
                }
                self.inner.get_kernel(obj, name)
            }
            fn submit_aql_packet(&self, q: QueueId, pkt_bytes: &[u8; 64]) -> Result<(), HalError> {
                let (pt, _, _, _) =
                    amda_hal::decode_aql_header(u16::from_le_bytes([pkt_bytes[0], pkt_bytes[1]]));
                if pt == AqlPacketType::KernelDispatch as u8 {
                    let pkt = KernelDispatchPacket::from_bytes(pkt_bytes);
                    if let Some(km) = self.native_kernels.lock().unwrap().get(&pkt.kernel_object) {
                        self.dispatched
                            .lock()
                            .unwrap()
                            .push((km.name.clone(), pkt.kernarg_address));
                        if pkt.completion_signal != 0 {
                            self.signal_store(SignalId(pkt.completion_signal), 0)?;
                        }
                        return Ok(());
                    }
                }
                self.inner.submit_aql_packet(q, pkt_bytes)
            }
        }

        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx942));
        let rec = Arc::new(RecordingBackend {
            inner: Arc::clone(&mock),
            next_id: AtomicU64::new(0x9100_0000),
            native_objs: Mutex::new(HashMap::new()),
            native_kernels: Mutex::new(HashMap::new()),
            dispatched: Mutex::new(Vec::new()),
        });
        let rt = Runtime::with_backend(Arc::clone(&rec) as Arc<dyn DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();
        ctx.set_force_mmq_fastpath(true);
        ctx.set_force_mmvq_fastpath(true);

        let quant_name = "_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3";
        let rope_name = "_Z9rope_neoxILb1ELb0EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib";
        let mmvq_name = "_Z13mul_mat_vec_qIL9ggml_type2ELi1ELb1ELb0ELb0EEvPKvS1_PKi31ggml_cuda_mm_fusion_args_devicePfjjjj";
        let ptx = format!(
            ".version 8.0\n.target sm_80\n.address_size 64\n\
             .visible .entry {quant_name}(\n\
               .param .u64 q0, .param .u64 q1, .param .u64 q2, .param .u64 q3,\n\
               .param .u64 q4, .param .u64 q5, .param .u64 q6, .param .u32 q7,\n\
               .param .align 4 .b8 q8[12]\n\
             ) {{ ret; }}\n\
             .visible .entry {rope_name}(\n\
               .param .u64 r0, .param .u64 r1, .param .u32 r2, .param .u32 r3,\n\
               .param .u32 r4, .param .u32 r5, .param .u32 r6, .param .u32 r7,\n\
               .param .u32 r8, .param .u32 r9, .param .u32 r10, .param .u32 r11,\n\
               .param .u32 r12, .param .u64 r13, .param .f32 r14, .param .f32 r15,\n\
               .param .f32 r16, .param .align 4 .b8 r17[8], .param .f32 r18,\n\
               .param .u64 r19, .param .u64 r20, .param .u32 r21, .param .u8 r22\n\
             ) {{ ret; }}\n\
             .visible .entry {mmvq_name}(\n\
               .param .u64 p0, .param .u64 p1, .param .u64 p2,\n\
               .param .align 8 .b8 p3[80], .param .u64 p4, .param .u32 p5,\n\
               .param .align 4 .b8 p6[12], .param .u32 p7, .param .u32 p8, .param .u32 p9,\n\
               .param .align 4 .b8 p10[12], .param .u32 p11, .param .u32 p12, .param .u32 p13,\n\
               .param .align 4 .b8 p14[12], .param .u32 p15, .param .u32 p16, .param .u32 p17,\n\
               .param .u32 p18\n\
             ) {{ ret; }}\n"
        );
        let module = ctx.load_module(ptx.as_bytes()).unwrap();
        let f_quant = module.get_function(quant_name).unwrap();
        let f_rope = module.get_function(rope_name).unwrap();
        let f_mmvq = module.get_function(mmvq_name).unwrap();

        let make_quant_ka = |x: u64, vy: u64, ne00: u64, ne0: u64| {
            let mut u3_one = [0u8; 12];
            u3_one[8..12].copy_from_slice(&1u32.to_le_bytes());
            let one32 = 1u32.to_le_bytes();
            pack_kernargs(
                &f_quant.metadata,
                &[
                    &x.to_le_bytes(),
                    &vy.to_le_bytes(),
                    &ne00.to_le_bytes(),
                    &ne00.to_le_bytes(),
                    &ne00.to_le_bytes(),
                    &ne00.to_le_bytes(),
                    &ne0.to_le_bytes(),
                    &one32,
                    &u3_one,
                ],
            )
            .unwrap()
        };
        let make_rope_ka = |x: u64, dst: u64, pos: u64| {
            let z32 = 0u32.to_le_bytes();
            let z64 = 0u64.to_le_bytes();
            let z8 = [0u8; 8];
            let hd = 64u32.to_le_bytes();
            let nh = 14u32.to_le_bytes();
            let one = 1u32.to_le_bytes();
            let one_b = [1u8];
            pack_kernargs(
                &f_rope.metadata,
                &[
                    &x.to_le_bytes(),
                    &dst.to_le_bytes(),
                    &hd,
                    &nh,
                    &one,
                    &hd,
                    &896u32.to_le_bytes(),
                    &896u32.to_le_bytes(),
                    &hd,
                    &896u32.to_le_bytes(),
                    &896u32.to_le_bytes(),
                    &hd,
                    &z32,
                    &pos.to_le_bytes(),
                    &1.0f32.to_le_bytes(),
                    &0.0f32.to_le_bytes(),
                    &1.0f32.to_le_bytes(),
                    &z8,
                    &1.0f32.to_le_bytes(),
                    &z64,
                    &z64,
                    &z32,
                    &one_b,
                ],
            )
            .unwrap()
        };
        let make_mmvq_ka = |vx: u64, vy: u64, dst: u64, ncols: u32, nrows: u32| {
            let fus = [0u8; 80];
            let mut u3_one = [0u8; 12];
            u3_one[8..12].copy_from_slice(&1u32.to_le_bytes());
            let srow = ncols / 32;
            let zero = 0u32.to_le_bytes();
            let zero64 = 0u64.to_le_bytes();
            pack_kernargs(
                &f_mmvq.metadata,
                &[
                    &vx.to_le_bytes(),
                    &vy.to_le_bytes(),
                    &zero64,
                    &fus,
                    &dst.to_le_bytes(),
                    &ncols.to_le_bytes(),
                    &u3_one,
                    &srow.to_le_bytes(),
                    &srow.to_le_bytes(),
                    &nrows.to_le_bytes(),
                    &u3_one,
                    &zero,
                    &zero,
                    &zero,
                    &u3_one,
                    &zero,
                    &zero,
                    &zero,
                    &zero,
                ],
            )
            .unwrap()
        };

        let d_pos = ctx.alloc(16).unwrap();
        // Exact 9-node `llama.cpp` layer sequence (`ne00 = 896`, padded `ne0 = 1024`, in-place `rope_neox(Q)`):
        // [#2 quant, #3 Q, #4 rope_neox(Q->Q), #5 dup quant, #6 K, #7 dup quant, #8 V, #13 quant, #14 Wo]
        let build = |norm_x: u64, attn_x: u64| {
            let mut g = ExecutionGraph::new();
            let vy = 0x700_0000u64;
            let q_out = 0x500_0000u64;
            let k_out = 0x510_0000u64;
            let v_out = 0x520_0000u64;
            let wo_out = 0x530_0000u64;
            let n0 = g
                .add_kernel_node(&f_quant, [4, 1, 1], [256, 1, 1], 0, make_quant_ka(norm_x, vy, 896, 1024), &[])
                .unwrap();
            let n1 = g
                .add_kernel_node(&f_mmvq, [896, 1, 1], [32, 4, 1], 0, make_mmvq_ka(0x100_0000, vy, q_out, 896, 896), &[n0])
                .unwrap();
            let n2 = g
                .add_kernel_node(&f_rope, [14, 1, 1], [1, 32, 1], 0, make_rope_ka(q_out, q_out, d_pos), &[n1])
                .unwrap();
            let n3 = g
                .add_kernel_node(&f_quant, [4, 1, 1], [256, 1, 1], 0, make_quant_ka(norm_x, vy, 896, 1024), &[n2])
                .unwrap();
            let n4 = g
                .add_kernel_node(&f_mmvq, [128, 1, 1], [32, 4, 1], 0, make_mmvq_ka(0x200_0000, vy, k_out, 896, 128), &[n3])
                .unwrap();
            let n5 = g
                .add_kernel_node(&f_quant, [4, 1, 1], [256, 1, 1], 0, make_quant_ka(norm_x, vy, 896, 1024), &[n4])
                .unwrap();
            let n6 = g
                .add_kernel_node(&f_mmvq, [128, 1, 1], [32, 4, 1], 0, make_mmvq_ka(0x300_0000, vy, v_out, 896, 128), &[n5])
                .unwrap();
            let n7 = g
                .add_kernel_node(&f_quant, [4, 1, 1], [256, 1, 1], 0, make_quant_ka(attn_x, vy, 896, 1024), &[n6])
                .unwrap();
            g.add_kernel_node(&f_mmvq, [896, 1, 1], [32, 4, 1], 0, make_mmvq_ka(0x400_0000, vy, wo_out, 896, 896), &[n7])
                .unwrap();
            g
        };

        let g1 = build(0x600_0000, 0x610_0000);
        let exec = ctx.instantiate_graph(&g1).unwrap();
        assert_eq!(exec.fused_pairs(), 6, "9 nodes must eliminate 6 dispatches (5 in QKV+quant + 1 in Wo+quant)");
        assert_eq!(exec.step_count(), 3, "9 nodes must collapse to [qkv3(flags=1), rope_neox(Q), mmvq_wo(flags=1)]");

        let g2 = build(0x620_0000, 0x630_0000);
        assert!(ctx.try_update_graph_in_place(&exec, &g2).unwrap());
        assert_eq!(exec.in_place_update_count(), 1);
        ctx.launch_graph(&exec, None).unwrap();
        ctx.synchronize().unwrap();

        let dispatched = rec.dispatched.lock().unwrap().clone();
        assert_eq!(dispatched.len(), 2, "2 native mmvq kernels + 1 MockBackend PTX rope_neox");
        assert_eq!(dispatched[0].0, "amda_ggml_mmvq_qkv3_w64_q4_0");
        assert_eq!(dispatched[1].0, "amda_ggml_mmvq_w64_q4_0");

        // Verify updated kernargs in VRAM carry `x_f32` (`0x620_0000` / `0x630_0000`) and `flags == 1`!
        let mut qkv_ka = [0u8; 112];
        let mut wo_ka = [0u8; 112];
        mock.copy_dtoh(0, &mut qkv_ka, dispatched[0].1).unwrap();
        mock.copy_dtoh(0, &mut wo_ka, dispatched[1].1).unwrap();
        assert_eq!(u64::from_le_bytes(qkv_ka[0..8].try_into().unwrap()), 0x620_0000);
        assert_eq!(u32::from_le_bytes(qkv_ka[108..112].try_into().unwrap()), 1);
        assert_eq!(u64::from_le_bytes(wo_ka[8..16].try_into().unwrap()), 0x630_0000);
        assert_eq!(u32::from_le_bytes(wo_ka[108..112].try_into().unwrap()), 1);

        drop(exec);
        ctx.free(d_pos).unwrap();
        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn m6_ggml_graph_fast_noop_update_preserves_batch() {
        use amda_hal::DeviceBackend;
        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx942));
        let rt = Runtime::with_backend(Arc::clone(&mock) as Arc<dyn DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();

        let ptx = ".version 8.0\n.target sm_80\n.address_size 64\n\
             .visible .entry noop_k(.param .u64 p0, .param .u32 p1) { ret; }\n";
        let module = ctx.load_module(ptx.as_bytes()).unwrap();
        let func = module.get_function("noop_k").unwrap();

        let build = |ptr: u64, val: u32| {
            let mut g = ExecutionGraph::new();
            let ka = pack_kernargs(&func.metadata, &[&ptr.to_le_bytes(), &val.to_le_bytes()]).unwrap();
            g.add_kernel_node(&func, [1, 1, 1], [64, 1, 1], 0, ka, &[]).unwrap();
            g
        };

        let g1 = build(0x100_0000, 7);
        let exec = ctx.instantiate_graph(&g1).unwrap();
        assert_eq!(exec.in_place_update_count(), 0);
        // Byte-identical graph hits `try_fast_noop_update` cleanly.
        assert!(ctx.try_update_graph_in_place(&exec, &g1).unwrap());
        assert_eq!(exec.in_place_update_count(), 1);
        // Changing an argument still updates cleanly via the in-place kernarg ring path.
        let g2 = build(0x200_0000, 9);
        assert!(ctx.try_update_graph_in_place(&exec, &g2).unwrap());
        assert_eq!(exec.in_place_update_count(), 2);
        ctx.launch_graph(&exec, None).unwrap();
        ctx.synchronize().unwrap();

        drop(exec);
        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn m6_ggml_fattn_combine_wo_aliased_dst_uses_alt_vy_scratch() {
        use amda_hal::DeviceBackend;
        struct RecordingMmvqBackend {
            inner: Arc<MockBackend>,
            next_id: std::sync::atomic::AtomicU64,
            native_objs: std::sync::Mutex<std::collections::HashMap<u64, Vec<(u64, amda_elf::KernelMetadata)>>>,
            native_kernels: std::sync::Mutex<std::collections::HashMap<u64, amda_elf::KernelMetadata>>,
            dispatched: std::sync::Mutex<Vec<(String, u64)>>,
        }
        impl RecordingMmvqBackend {
            fn new(inner: Arc<MockBackend>, start_id: u64) -> Arc<Self> {
                Arc::new(Self {
                    inner,
                    next_id: std::sync::atomic::AtomicU64::new(start_id),
                    native_objs: std::sync::Mutex::new(std::collections::HashMap::new()),
                    native_kernels: std::sync::Mutex::new(std::collections::HashMap::new()),
                    dispatched: std::sync::Mutex::new(Vec::new()),
                })
            }
        }
        impl amda_hal::DeviceBackend for RecordingMmvqBackend {
            fn devices(&self) -> &[amda_hal::DeviceInfo] { self.inner.devices() }
            fn alloc_vram(&self, d: usize, sz: usize, al: usize) -> Result<u64, amda_hal::HalError> { self.inner.alloc_vram(d, sz, al) }
            fn free_vram(&self, d: usize, ptr: u64) -> Result<(), amda_hal::HalError> { self.inner.free_vram(d, ptr) }
            fn register_userptr(&self, d: usize, p: *mut u8, sz: usize) -> Result<u64, amda_hal::HalError> { self.inner.register_userptr(d, p, sz) }
            fn unregister_userptr(&self, d: usize, gp: u64) -> Result<(), amda_hal::HalError> { self.inner.unregister_userptr(d, gp) }
            fn copy_htod(&self, d: usize, dst: u64, src: &[u8]) -> Result<(), amda_hal::HalError> { self.inner.copy_htod(d, dst, src) }
            fn copy_dtoh(&self, d: usize, dst: &mut [u8], src: u64) -> Result<(), amda_hal::HalError> { self.inner.copy_dtoh(d, dst, src) }
            fn copy_dtod(&self, d: usize, dst: u64, src: u64, len: usize) -> Result<(), amda_hal::HalError> { self.inner.copy_dtod(d, dst, src, len) }
            fn create_queue(&self, d: usize, sz: usize) -> Result<amda_hal::QueueId, amda_hal::HalError> { self.inner.create_queue(d, sz) }
            fn destroy_queue(&self, q: amda_hal::QueueId) -> Result<(), amda_hal::HalError> { self.inner.destroy_queue(q) }
            fn create_signal(&self, init: i64) -> Result<amda_hal::SignalId, amda_hal::HalError> { self.inner.create_signal(init) }
            fn destroy_signal(&self, s: amda_hal::SignalId) -> Result<(), amda_hal::HalError> { self.inner.destroy_signal(s) }
            fn signal_load(&self, s: amda_hal::SignalId) -> Result<i64, amda_hal::HalError> { self.inner.signal_load(s) }
            fn signal_store(&self, s: amda_hal::SignalId, v: i64) -> Result<(), amda_hal::HalError> { self.inner.signal_store(s, v) }
            fn signal_wait(&self, s: amda_hal::SignalId, exp: i64) -> Result<(), amda_hal::HalError> { self.inner.signal_wait(s, exp) }
            fn load_code_object(&self, d: usize, hsaco: &[u8]) -> Result<amda_hal::CodeObjectId, amda_hal::HalError> {
                let parsed = amda_elf::parse_hsaco(hsaco).map_err(|e| amda_hal::HalError::InvalidCodeObject(e.to_string()))?;
                if parsed.amda_ir_payload.is_some() {
                    return self.inner.load_code_object(d, hsaco);
                }
                let oid = self.next_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let mut list = Vec::with_capacity(parsed.kernels.len());
                let mut nk = self.native_kernels.lock().unwrap();
                for km in parsed.kernels {
                    let kid = self.next_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    nk.insert(kid, km.clone());
                    list.push((kid, km));
                }
                self.native_objs.lock().unwrap().insert(oid, list);
                Ok(amda_hal::CodeObjectId(oid))
            }
            fn unload_code_object(&self, obj: amda_hal::CodeObjectId) -> Result<(), amda_hal::HalError> {
                if let Some(list) = self.native_objs.lock().unwrap().remove(&obj.0) {
                    let mut nk = self.native_kernels.lock().unwrap();
                    for (kid, _) in list { nk.remove(&kid); }
                    return Ok(());
                }
                self.inner.unload_code_object(obj)
            }
            fn get_kernel(&self, obj: amda_hal::CodeObjectId, name: &str) -> Result<(amda_hal::KernelHandle, amda_elf::KernelMetadata), amda_hal::HalError> {
                if let Some(list) = self.native_objs.lock().unwrap().get(&obj.0) {
                    for (kid, km) in list {
                        if km.name == name { return Ok((amda_hal::KernelHandle(*kid), km.clone())); }
                    }
                    return Err(amda_hal::HalError::KernelNotFound(name.to_owned()));
                }
                self.inner.get_kernel(obj, name)
            }
            fn submit_aql_packet(&self, q: amda_hal::QueueId, pkt_bytes: &[u8; 64]) -> Result<(), amda_hal::HalError> {
                let (pt, _, _, _) = amda_hal::decode_aql_header(u16::from_le_bytes([pkt_bytes[0], pkt_bytes[1]]));
                if pt == amda_hal::AqlPacketType::KernelDispatch as u8 {
                    let pkt = amda_hal::KernelDispatchPacket::from_bytes(pkt_bytes);
                    if let Some(km) = self.native_kernels.lock().unwrap().get(&pkt.kernel_object) {
                        self.dispatched.lock().unwrap().push((km.name.clone(), pkt.kernarg_address));
                        if pkt.completion_signal != 0 {
                            self.signal_store(amda_hal::SignalId(pkt.completion_signal), 0)?;
                        }
                        return Ok(());
                    }
                }
                self.inner.submit_aql_packet(q, pkt_bytes)
            }
        }

        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx942));
        let rec = RecordingMmvqBackend::new(Arc::clone(&mock), 0x9200_0000);
        let rt = Runtime::with_backend(Arc::clone(&rec) as Arc<dyn amda_hal::DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();
        ctx.set_force_mmvq_fastpath(true);

        let fc_name = "_Z26flash_attn_combine_resultsILi64EEvPKfPK6float2Pfi";
        let quant_name = "_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3";
        let mmvq_name = "_Z13mul_mat_vec_qIL9ggml_type2ELi1ELb1ELb0ELb0EEvPKvS1_PKi31ggml_cuda_mm_fusion_args_devicePfjjjj";
        let ptx = format!(
            ".version 8.0\n.target sm_80\n.address_size 64\n\
             .visible .entry {fc_name}(\n\
               .param .u64 fc0, .param .u64 fc1, .param .u64 fc2, .param .u32 fc3\n\
             ) {{ ret; }}\n\
             .visible .entry {quant_name}(\n\
               .param .u64 q0, .param .u64 q1, .param .u64 q2, .param .u64 q3,\n\
               .param .u64 q4, .param .u64 q5, .param .u64 q6, .param .u32 q7,\n\
               .param .align 4 .b8 q8[12]\n\
             ) {{ ret; }}\n\
             .visible .entry {mmvq_name}(\n\
               .param .u64 p0, .param .u64 p1, .param .u64 p2,\n\
               .param .align 8 .b8 p3[80], .param .u64 p4, .param .u32 p5,\n\
               .param .align 4 .b8 p6[12], .param .u32 p7, .param .u32 p8, .param .u32 p9,\n\
               .param .align 4 .b8 p10[12], .param .u32 p11, .param .u32 p12, .param .u32 p13,\n\
               .param .align 4 .b8 p14[12], .param .u32 p15, .param .u32 p16, .param .u32 p17,\n\
               .param .u32 p18\n\
             ) {{ ret; }}\n"
        );
        let module = ctx.load_module(ptx.as_bytes()).unwrap();
        let f_fc = module.get_function(fc_name).unwrap();
        let f_quant = module.get_function(quant_name).unwrap();
        let f_mmvq = module.get_function(mmvq_name).unwrap();

        let vkq_parts = 0x700_0000u64;
        let vkq_meta = 0x710_0000u64;
        let fc_dst = 0x720_0000u64;
        let wo_dst = vkq_parts; // Aliases both `vkq_parts` and `vy`!
        let vy_alias = vkq_parts;

        let fc_ka = pack_kernargs(
            &f_fc.metadata,
            &[
                &vkq_parts.to_le_bytes(),
                &vkq_meta.to_le_bytes(),
                &fc_dst.to_le_bytes(),
                &4u32.to_le_bytes(),
            ],
        )
        .unwrap();
        let mut u3_one = [0u8; 12];
        u3_one[8..12].copy_from_slice(&1u32.to_le_bytes());
        let q_ka = pack_kernargs(
            &f_quant.metadata,
            &[
                &fc_dst.to_le_bytes(),
                &vy_alias.to_le_bytes(),
                &896u64.to_le_bytes(),
                &896u64.to_le_bytes(),
                &896u64.to_le_bytes(),
                &896u64.to_le_bytes(),
                &1024u64.to_le_bytes(),
                &1u32.to_le_bytes(),
                &u3_one,
            ],
        )
        .unwrap();
        let fus = [0u8; 80];
        let srow = 896u32 / 32;
        let z32 = 0u32.to_le_bytes();
        let wo_ka = pack_kernargs(
            &f_mmvq.metadata,
            &[
                &0x400_0000u64.to_le_bytes(),
                &vy_alias.to_le_bytes(),
                &0u64.to_le_bytes(),
                &fus,
                &wo_dst.to_le_bytes(),
                &896u32.to_le_bytes(),
                &u3_one,
                &srow.to_le_bytes(),
                &srow.to_le_bytes(),
                &896u32.to_le_bytes(),
                &u3_one,
                &z32,
                &z32,
                &z32,
                &u3_one,
                &z32,
                &z32,
                &z32,
                &z32,
            ],
        )
        .unwrap();

        let mut g = ExecutionGraph::new();
        let n0 = g.add_kernel_node(&f_fc, [1, 14, 1], [64, 1, 1], 0, fc_ka, &[]).unwrap();
        let n1 = g.add_kernel_node(&f_quant, [4, 1, 1], [256, 1, 1], 0, q_ka, &[n0]).unwrap();
        g.add_kernel_node(&f_mmvq, [896, 1, 1], [32, 4, 1], 0, wo_ka, &[n1]).unwrap();

        let exec = ctx.instantiate_graph(&g).unwrap();
        assert_eq!(exec.fused_pairs(), 1, "fattn_combine + quantize_q8_1 should fuse");
        assert_eq!(exec.step_count(), 2, "3 nodes should collapse into [amda_ggml_fattn_combine_q8_1, Wo]");

        ctx.launch_graph(&exec, None).unwrap();
        ctx.synchronize().unwrap();

        let dispatched = rec.dispatched.lock().unwrap().clone();
        assert_eq!(dispatched.len(), 2);
        assert_eq!(dispatched[0].0, "amda_ggml_fattn_combine_q8_1");
        assert_eq!(dispatched[1].0, "amda_ggml_mmvq_w64_q4_0");

        let mut fc_live = [0u8; 48];
        let mut wo_live = [0u8; 112];
        mock.copy_dtoh(0, &mut fc_live, dispatched[0].1).unwrap();
        mock.copy_dtoh(0, &mut wo_live, dispatched[1].1).unwrap();
        let alt_vy_fc = u64::from_le_bytes(fc_live[24..32].try_into().unwrap());
        let alt_vy_wo = u64::from_le_bytes(wo_live[8..16].try_into().unwrap());
        assert_eq!(alt_vy_fc, alt_vy_wo, "fattn_combine_q8_1 and Wo must share redirected alt_vy_scratch");
        assert_ne!(alt_vy_fc, vy_alias, "alt_vy_scratch must de-alias vy_alias == vkq_parts/wo_dst");
        assert_ne!(alt_vy_fc, 0);

        drop(exec);
        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn m6_ggml_qkv3_dealias_q_raw_and_concurrent_rope_set_rows() {
        let _env_lock = Q8_1_FUSION_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _g_w64_off = EnvVarGuard::remove("AMDA_ENABLE_W64_Q8_1_FUSION");
        use amda_elf::{parse_hsaco, KernelMetadata};
        use amda_hal::{
            AqlPacketType, CodeObjectId, DeviceBackend, DeviceInfo, HalError, KernelDispatchPacket,
            KernelHandle, QueueId, SignalId,
        };
        use std::collections::HashMap;
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::Mutex;

        struct RecBackend {
            inner: Arc<MockBackend>,
            next_id: AtomicU64,
            native_objs: Mutex<HashMap<u64, Vec<(u64, KernelMetadata)>>>,
            native_kernels: Mutex<HashMap<u64, KernelMetadata>>,
            dispatched: Mutex<Vec<(String, u64)>>,
        }
        impl DeviceBackend for RecBackend {
            fn devices(&self) -> &[DeviceInfo] { self.inner.devices() }
            fn alloc_vram(&self, d: usize, sz: usize, al: usize) -> Result<u64, HalError> { self.inner.alloc_vram(d, sz, al) }
            fn free_vram(&self, d: usize, ptr: u64) -> Result<(), HalError> { self.inner.free_vram(d, ptr) }
            fn register_userptr(&self, d: usize, p: *mut u8, sz: usize) -> Result<u64, HalError> { self.inner.register_userptr(d, p, sz) }
            fn unregister_userptr(&self, d: usize, gp: u64) -> Result<(), HalError> { self.inner.unregister_userptr(d, gp) }
            fn copy_htod(&self, d: usize, dst: u64, src: &[u8]) -> Result<(), HalError> { self.inner.copy_htod(d, dst, src) }
            fn copy_dtoh(&self, d: usize, dst: &mut [u8], src: u64) -> Result<(), HalError> { self.inner.copy_dtoh(d, dst, src) }
            fn copy_dtod(&self, d: usize, dst: u64, src: u64, len: usize) -> Result<(), HalError> { self.inner.copy_dtod(d, dst, src, len) }
            fn create_queue(&self, d: usize, sz: usize) -> Result<QueueId, HalError> { self.inner.create_queue(d, sz) }
            fn destroy_queue(&self, q: QueueId) -> Result<(), HalError> { self.inner.destroy_queue(q) }
            fn create_signal(&self, init: i64) -> Result<SignalId, HalError> { self.inner.create_signal(init) }
            fn destroy_signal(&self, s: SignalId) -> Result<(), HalError> { self.inner.destroy_signal(s) }
            fn signal_load(&self, s: SignalId) -> Result<i64, HalError> { self.inner.signal_load(s) }
            fn signal_store(&self, s: SignalId, v: i64) -> Result<(), HalError> { self.inner.signal_store(s, v) }
            fn signal_wait(&self, s: SignalId, exp: i64) -> Result<(), HalError> { self.inner.signal_wait(s, exp) }
            fn load_code_object(&self, d: usize, hsaco: &[u8]) -> Result<CodeObjectId, HalError> {
                let parsed = parse_hsaco(hsaco).map_err(|e| HalError::InvalidCodeObject(e.to_string()))?;
                if parsed.amda_ir_payload.is_some() {
                    return self.inner.load_code_object(d, hsaco);
                }
                let oid = self.next_id.fetch_add(1, Ordering::Relaxed);
                let mut list = Vec::with_capacity(parsed.kernels.len());
                let mut nk = self.native_kernels.lock().unwrap();
                for km in parsed.kernels {
                    let kid = self.next_id.fetch_add(1, Ordering::Relaxed);
                    nk.insert(kid, km.clone());
                    list.push((kid, km));
                }
                self.native_objs.lock().unwrap().insert(oid, list);
                Ok(CodeObjectId(oid))
            }
            fn unload_code_object(&self, obj: CodeObjectId) -> Result<(), HalError> {
                if let Some(list) = self.native_objs.lock().unwrap().remove(&obj.0) {
                    let mut nk = self.native_kernels.lock().unwrap();
                    for (kid, _) in list { nk.remove(&kid); }
                    return Ok(());
                }
                self.inner.unload_code_object(obj)
            }
            fn get_kernel(&self, obj: CodeObjectId, name: &str) -> Result<(KernelHandle, KernelMetadata), HalError> {
                if let Some(list) = self.native_objs.lock().unwrap().get(&obj.0) {
                    for (kid, km) in list {
                        if km.name == name { return Ok((KernelHandle(*kid), km.clone())); }
                    }
                    return Err(HalError::KernelNotFound(name.to_owned()));
                }
                self.inner.get_kernel(obj, name)
            }
            fn submit_aql_packet(&self, q: QueueId, pkt_bytes: &[u8; 64]) -> Result<(), HalError> {
                let (pt, _, _, _) = amda_hal::decode_aql_header(u16::from_le_bytes([pkt_bytes[0], pkt_bytes[1]]));
                if pt == AqlPacketType::KernelDispatch as u8 {
                    let pkt = KernelDispatchPacket::from_bytes(pkt_bytes);
                    if let Some(km) = self.native_kernels.lock().unwrap().get(&pkt.kernel_object) {
                        self.dispatched.lock().unwrap().push((km.name.clone(), pkt.kernarg_address));
                        if pkt.completion_signal != 0 {
                            self.signal_store(SignalId(pkt.completion_signal), 0)?;
                        }
                        return Ok(());
                    }
                }
                self.inner.submit_aql_packet(q, pkt_bytes)
            }
        }

        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx942));
        let rec = Arc::new(RecBackend {
            inner: Arc::clone(&mock),
            next_id: AtomicU64::new(0x9300_0000),
            native_objs: Mutex::new(HashMap::new()),
            native_kernels: Mutex::new(HashMap::new()),
            dispatched: Mutex::new(Vec::new()),
        });
        let rt = Runtime::with_backend(Arc::clone(&rec) as Arc<dyn DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();
        ctx.set_force_mmq_fastpath(true);
        ctx.set_force_mmvq_fastpath(true);

        let quant_name = "_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3";
        let rope_name = "_Z9rope_neoxILb1ELb0EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib";
        let mmvq_name = "_Z13mul_mat_vec_qIL9ggml_type2ELi1ELb1ELb0ELb0EEvPKvS1_PKi31ggml_cuda_mm_fusion_args_devicePfjjjj";
        let set_rows_name = "_Z10k_set_rowsI6__halfllEvPKfPKlPcmmmmmmmmmmm";
        let ptx = format!(
            ".version 8.0\n.target sm_80\n.address_size 64\n\
             .visible .entry {quant_name}(\n\
               .param .u64 q0, .param .u64 q1, .param .u64 q2, .param .u64 q3,\n\
               .param .u64 q4, .param .u64 q5, .param .u64 q6, .param .u32 q7,\n\
               .param .align 4 .b8 q8[12]\n\
             ) {{ ret; }}\n\
             .visible .entry {rope_name}(\n\
               .param .u64 r0, .param .u64 r1, .param .u32 r2, .param .u32 r3,\n\
               .param .u32 r4, .param .u32 r5, .param .u32 r6, .param .u32 r7,\n\
               .param .u32 r8, .param .u32 r9, .param .u32 r10, .param .u32 r11,\n\
               .param .u32 r12, .param .u64 r13, .param .f32 r14, .param .f32 r15,\n\
               .param .f32 r16, .param .align 4 .b8 r17[8], .param .f32 r18,\n\
               .param .u64 r19, .param .u64 r20, .param .u32 r21, .param .u8 r22\n\
             ) {{ ret; }}\n\
             .visible .entry {mmvq_name}(\n\
               .param .u64 p0, .param .u64 p1, .param .u64 p2,\n\
               .param .align 8 .b8 p3[80], .param .u64 p4, .param .u32 p5,\n\
               .param .align 4 .b8 p6[12], .param .u32 p7, .param .u32 p8, .param .u32 p9,\n\
               .param .align 4 .b8 p10[12], .param .u32 p11, .param .u32 p12, .param .u32 p13,\n\
               .param .align 4 .b8 p14[12], .param .u32 p15, .param .u32 p16, .param .u32 p17,\n\
               .param .u32 p18\n\
             ) {{ ret; }}\n\
             .visible .entry {set_rows_name}(\n\
               .param .u64 s0, .param .u64 s1, .param .u64 s2, .param .u64 s3,\n\
               .param .u64 s4, .param .u64 s5, .param .u64 s6, .param .u64 s7,\n\
               .param .u64 s8, .param .u64 s9, .param .u64 s10, .param .u64 s11,\n\
               .param .u64 s12, .param .u64 s13, .param .u64 s14, .param .u64 s15,\n\
               .param .u64 s16, .param .u64 s17, .param .u64 s18, .param .u64 s19,\n\
               .param .u64 s20, .param .u64 s21\n\
             ) {{ ret; }}\n"
        );
        let module = ctx.load_module(ptx.as_bytes()).unwrap();
        let f_quant = module.get_function(quant_name).unwrap();
        let f_rope = module.get_function(rope_name).unwrap();
        let f_mmvq = module.get_function(mmvq_name).unwrap();
        let f_set_rows = module.get_function(set_rows_name).unwrap();

        let make_quant_ka = |x: u64, vy: u64| {
            let mut u3_one = [0u8; 12];
            u3_one[8..12].copy_from_slice(&1u32.to_le_bytes());
            pack_kernargs(
                &f_quant.metadata,
                &[
                    &x.to_le_bytes(),
                    &vy.to_le_bytes(),
                    &896u64.to_le_bytes(),
                    &896u64.to_le_bytes(),
                    &896u64.to_le_bytes(),
                    &896u64.to_le_bytes(),
                    &1024u64.to_le_bytes(),
                    &1u32.to_le_bytes(),
                    &u3_one,
                ],
            )
            .unwrap()
        };
        let make_rope_ka = |x: u64, dst: u64, pos: u64, nh: u32| {
            let hd = 64u32.to_le_bytes();
            let row_s = (nh * 64).to_le_bytes();
            pack_kernargs(
                &f_rope.metadata,
                &[
                    &x.to_le_bytes(),
                    &dst.to_le_bytes(),
                    &hd,
                    &nh.to_le_bytes(),
                    &1u32.to_le_bytes(),
                    &hd,
                    &row_s,
                    &row_s,
                    &hd,
                    &row_s,
                    &row_s,
                    &hd,
                    &0u32.to_le_bytes(),
                    &pos.to_le_bytes(),
                    &1.0f32.to_le_bytes(),
                    &0.0f32.to_le_bytes(),
                    &1.0f32.to_le_bytes(),
                    &[0u8; 8],
                    &1.0f32.to_le_bytes(),
                    &0u64.to_le_bytes(),
                    &0u64.to_le_bytes(),
                    &0u32.to_le_bytes(),
                    &[1u8],
                ],
            )
            .unwrap()
        };
        let make_mmvq_ka = |vx: u64, vy: u64, dst: u64, ncols: u32, nrows: u32| {
            let fus = [0u8; 80];
            let mut u3_one = [0u8; 12];
            u3_one[8..12].copy_from_slice(&1u32.to_le_bytes());
            let srow = ncols / 32;
            let z = 0u32.to_le_bytes();
            pack_kernargs(
                &f_mmvq.metadata,
                &[
                    &vx.to_le_bytes(),
                    &vy.to_le_bytes(),
                    &0u64.to_le_bytes(),
                    &fus,
                    &dst.to_le_bytes(),
                    &ncols.to_le_bytes(),
                    &u3_one,
                    &srow.to_le_bytes(),
                    &srow.to_le_bytes(),
                    &nrows.to_le_bytes(),
                    &u3_one,
                    &z,
                    &z,
                    &z,
                    &u3_one,
                    &z,
                    &z,
                    &z,
                    &z,
                ],
            )
            .unwrap()
        };

        let d_pos = ctx.alloc(16).unwrap();
        let kv_v_dst = ctx.alloc(8192).unwrap();
        let vy = 0x700_0000u64;
        let norm_x = 0x600_0000u64;
        // `Q` and `K` share `0x500_0000` (realistic `ggml_gallocr` reuse after out-of-place `rope_neox(Q)`).
        let q_raw = 0x500_0000u64;
        let q_rope_dst = 0x540_0000u64;
        let k_rope_dst = 0x550_0000u64;
        let v_raw = 0x520_0000u64;

        let sr_ka = pack_kernargs(
            &f_set_rows.metadata,
            &[
                &v_raw.to_le_bytes(),
                &d_pos.to_le_bytes(),
                &kv_v_dst.to_le_bytes(),
                &128u64.to_le_bytes(),
                &1u64.to_le_bytes(),
                &1u64.to_le_bytes(),
                &1u64.to_le_bytes(),
                &128u64.to_le_bytes(),
                &128u64.to_le_bytes(),
                &128u64.to_le_bytes(),
                &128u64.to_le_bytes(),
                &1u64.to_le_bytes(),
                &1u64.to_le_bytes(),
                &1u64.to_le_bytes(),
                &1u64.to_le_bytes(),
                &1u64.to_le_bytes(),
                &1u64.to_le_bytes(),
                &1u64.to_le_bytes(),
                &2u64.to_le_bytes(),
                &256u64.to_le_bytes(),
                &256u64.to_le_bytes(),
                &256u64.to_le_bytes(),
            ],
        )
        .unwrap();

        let build = |x_src: u64, d_pos_p: u64| {
            let mut g = ExecutionGraph::new();
            let n0 = g.add_kernel_node(&f_quant, [4, 1, 1], [256, 1, 1], 0, make_quant_ka(x_src, vy), &[]).unwrap();
            let n1 = g.add_kernel_node(&f_mmvq, [896, 1, 1], [32, 4, 1], 0, make_mmvq_ka(0x100_0000, vy, q_raw, 896, 896), &[n0]).unwrap();
            let n2 = g.add_kernel_node(&f_rope, [14, 1, 1], [1, 32, 1], 0, make_rope_ka(q_raw, q_rope_dst, d_pos_p, 14), &[n1]).unwrap();
            let n3 = g.add_kernel_node(&f_quant, [4, 1, 1], [256, 1, 1], 0, make_quant_ka(x_src, vy), &[n2]).unwrap();
            let n4 = g.add_kernel_node(&f_mmvq, [128, 1, 1], [32, 4, 1], 0, make_mmvq_ka(0x200_0000, vy, q_raw, 896, 128), &[n3]).unwrap();
            let n5 = g.add_kernel_node(&f_quant, [4, 1, 1], [256, 1, 1], 0, make_quant_ka(x_src, vy), &[n4]).unwrap();
            let n6 = g.add_kernel_node(&f_mmvq, [128, 1, 1], [32, 4, 1], 0, make_mmvq_ka(0x300_0000, vy, v_raw, 896, 128), &[n5]).unwrap();
            let n7 = g.add_kernel_node(&f_rope, [2, 1, 1], [1, 32, 1], 0, make_rope_ka(q_raw, k_rope_dst, d_pos_p, 2), &[n6]).unwrap();
            g.add_kernel_node(&f_set_rows, [1, 1, 1], [256, 1, 1], 0, sr_ka.clone(), &[n7]).unwrap();
            g
        };

        let g = build(norm_x, d_pos);
        let exec = ctx.instantiate_graph(&g).unwrap();
        // With `w64_q8_1_fusion` off by default, `n0` stays a separate `quantize_q8_1` (avoiding
        // `qkv3_w64` `flags=1` inline dynamic-LDS quantize across 1,024 WGs), while duplicate
        // `n3`/`n5` are elided and `Q+K+V` merge via `alt_q_scratch` de-aliasing (9 -> 5 steps).
        assert_eq!(exec.fused_pairs(), 4, "dup quant elision + Q+K+V must fuse via alt_q_scratch de-aliasing");
        assert_eq!(exec.step_count(), 5, "9 nodes collapse to [quant, qkv3, rope(Q), rope(K), k_set_rows(V)]");
        assert!(
            exec.concurrent_packet_count() >= 2,
            "rope(Q), rope(K), and k_set_rows(V) should issue concurrently without redundant barriers (got {})",
            exec.concurrent_packet_count()
        );

        let g2 = build(0x620_0000, d_pos);
        assert!(ctx.try_update_graph_in_place(&exec, &g2).unwrap(), "in-place update must preserve de-aliased qkv3");
        assert_eq!(exec.in_place_update_count(), 1);

        ctx.launch_graph(&exec, None).unwrap();
        ctx.synchronize().unwrap();
        let dispatched = rec.dispatched.lock().unwrap().clone();
        assert_eq!(dispatched.len(), 2);
        assert_eq!(dispatched[0].0, "amda_ggml_quantize_q8_1_f32");
        assert_eq!(dispatched[1].0, "amda_ggml_mmvq_qkv3_w64_q4_0");

        let mut q_ka = [0u8; 48];
        mock.copy_dtoh(0, &mut q_ka, dispatched[0].1).unwrap();
        assert_eq!(u64::from_le_bytes(q_ka[0..8].try_into().unwrap()), 0x620_0000);
        assert_eq!(u64::from_le_bytes(q_ka[8..16].try_into().unwrap()), vy);

        let mut qkv_ka = [0u8; 112];
        mock.copy_dtoh(0, &mut qkv_ka, dispatched[1].1).unwrap();
        let actual_q_dst = u64::from_le_bytes(qkv_ka[16..24].try_into().unwrap());
        let actual_k_dst = u64::from_le_bytes(qkv_ka[40..48].try_into().unwrap());
        let actual_v_dst = u64::from_le_bytes(qkv_ka[64..72].try_into().unwrap());
        assert_ne!(actual_q_dst, q_raw, "Q dst must be redirected to alt_q_scratch");
        assert_eq!(actual_k_dst, q_raw, "K keeps original q_raw buffer");
        assert_eq!(actual_v_dst, v_raw, "V keeps original v_raw buffer");
        assert_eq!(u64::from_le_bytes(qkv_ka[0..8].try_into().unwrap()), vy);
        assert_eq!(u32::from_le_bytes(qkv_ka[108..112].try_into().unwrap()), 0);

        drop(exec);
        ctx.free(kv_v_dst).unwrap();
        ctx.free(d_pos).unwrap();
        ctx.unload_module(module).unwrap();
    }

    struct RecordingNativeBackend {
        inner: Arc<MockBackend>,
        next_id: std::sync::atomic::AtomicU64,
        native_objs:
            std::sync::Mutex<std::collections::HashMap<u64, Vec<(u64, amda_elf::KernelMetadata)>>>,
        native_kernels: std::sync::Mutex<std::collections::HashMap<u64, amda_elf::KernelMetadata>>,
        dispatched: std::sync::Mutex<Vec<(String, u64)>>,
    }

    impl RecordingNativeBackend {
        fn new(inner: Arc<MockBackend>, start_id: u64) -> Arc<Self> {
            Arc::new(Self {
                inner,
                next_id: std::sync::atomic::AtomicU64::new(start_id),
                native_objs: std::sync::Mutex::new(std::collections::HashMap::new()),
                native_kernels: std::sync::Mutex::new(std::collections::HashMap::new()),
                dispatched: std::sync::Mutex::new(Vec::new()),
            })
        }
    }

    impl amda_hal::DeviceBackend for RecordingNativeBackend {
        fn devices(&self) -> &[amda_hal::DeviceInfo] { self.inner.devices() }
        fn alloc_vram(&self, d: usize, sz: usize, al: usize) -> Result<u64, amda_hal::HalError> { self.inner.alloc_vram(d, sz, al) }
        fn free_vram(&self, d: usize, ptr: u64) -> Result<(), amda_hal::HalError> { self.inner.free_vram(d, ptr) }
        fn register_userptr(&self, d: usize, p: *mut u8, sz: usize) -> Result<u64, amda_hal::HalError> { self.inner.register_userptr(d, p, sz) }
        fn unregister_userptr(&self, d: usize, gp: u64) -> Result<(), amda_hal::HalError> { self.inner.unregister_userptr(d, gp) }
        fn copy_htod(&self, d: usize, dst: u64, src: &[u8]) -> Result<(), amda_hal::HalError> { self.inner.copy_htod(d, dst, src) }
        fn copy_dtoh(&self, d: usize, dst: &mut [u8], src: u64) -> Result<(), amda_hal::HalError> { self.inner.copy_dtoh(d, dst, src) }
        fn copy_dtod(&self, d: usize, dst: u64, src: u64, len: usize) -> Result<(), amda_hal::HalError> { self.inner.copy_dtod(d, dst, src, len) }
        fn create_queue(&self, d: usize, sz: usize) -> Result<amda_hal::QueueId, amda_hal::HalError> { self.inner.create_queue(d, sz) }
        fn destroy_queue(&self, q: amda_hal::QueueId) -> Result<(), amda_hal::HalError> { self.inner.destroy_queue(q) }
        fn create_signal(&self, init: i64) -> Result<amda_hal::SignalId, amda_hal::HalError> { self.inner.create_signal(init) }
        fn destroy_signal(&self, s: amda_hal::SignalId) -> Result<(), amda_hal::HalError> { self.inner.destroy_signal(s) }
        fn signal_load(&self, s: amda_hal::SignalId) -> Result<i64, amda_hal::HalError> { self.inner.signal_load(s) }
        fn signal_store(&self, s: amda_hal::SignalId, v: i64) -> Result<(), amda_hal::HalError> { self.inner.signal_store(s, v) }
        fn signal_wait(&self, s: amda_hal::SignalId, exp: i64) -> Result<(), amda_hal::HalError> { self.inner.signal_wait(s, exp) }
        fn load_code_object(&self, d: usize, hsaco: &[u8]) -> Result<amda_hal::CodeObjectId, amda_hal::HalError> {
            let parsed = amda_elf::parse_hsaco(hsaco).map_err(|e| amda_hal::HalError::InvalidCodeObject(e.to_string()))?;
            if parsed.amda_ir_payload.is_some() {
                return self.inner.load_code_object(d, hsaco);
            }
            let oid = self.next_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut list = Vec::with_capacity(parsed.kernels.len());
            let mut nk = self.native_kernels.lock().unwrap();
            for km in parsed.kernels {
                let kid = self.next_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                nk.insert(kid, km.clone());
                list.push((kid, km));
            }
            self.native_objs.lock().unwrap().insert(oid, list);
            Ok(amda_hal::CodeObjectId(oid))
        }
        fn unload_code_object(&self, obj: amda_hal::CodeObjectId) -> Result<(), amda_hal::HalError> {
            if let Some(list) = self.native_objs.lock().unwrap().remove(&obj.0) {
                let mut nk = self.native_kernels.lock().unwrap();
                for (kid, _) in list { nk.remove(&kid); }
                return Ok(());
            }
            self.inner.unload_code_object(obj)
        }
        fn get_kernel(&self, obj: amda_hal::CodeObjectId, name: &str) -> Result<(amda_hal::KernelHandle, amda_elf::KernelMetadata), amda_hal::HalError> {
            if let Some(list) = self.native_objs.lock().unwrap().get(&obj.0) {
                for (kid, km) in list {
                    if km.name == name { return Ok((amda_hal::KernelHandle(*kid), km.clone())); }
                }
                return Err(amda_hal::HalError::KernelNotFound(name.to_owned()));
            }
            self.inner.get_kernel(obj, name)
        }
        fn submit_aql_packet(&self, q: amda_hal::QueueId, pkt_bytes: &[u8; 64]) -> Result<(), amda_hal::HalError> {
            let (pt, _, _, _) = amda_hal::decode_aql_header(u16::from_le_bytes([pkt_bytes[0], pkt_bytes[1]]));
            if pt == amda_hal::AqlPacketType::KernelDispatch as u8 {
                let pkt = amda_hal::KernelDispatchPacket::from_bytes(pkt_bytes);
                if let Some(km) = self.native_kernels.lock().unwrap().get(&pkt.kernel_object) {
                    self.dispatched.lock().unwrap().push((km.name.clone(), pkt.kernarg_address));
                    if pkt.completion_signal != 0 {
                        self.signal_store(amda_hal::SignalId(pkt.completion_signal), 0)?;
                    }
                    return Ok(());
                }
            }
            self.inner.submit_aql_packet(q, pkt_bytes)
        }
    }

    #[test]
    fn m6_ggml_mmvq_glu_q8_1_fuses_with_aliased_vy_across_fattn_tile() {
        use amda_hal::DeviceBackend;
        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx942));
        let rec = RecordingNativeBackend::new(Arc::clone(&mock), 0x9400_0000);
        let rt = Runtime::with_backend(Arc::clone(&rec) as Arc<dyn amda_hal::DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();
        ctx.set_force_mmvq_fastpath(true);

        let mmvq_name = "_Z13mul_mat_vec_qIL9ggml_type2ELi1ELb1ELb0ELb0EEvPKvS1_PKi31ggml_cuda_mm_fusion_args_devicePfjjjj";
        let quant_name = "_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3";
        let ft_name = "_Z15flash_attn_tileILi64ELi64EEvPKfS0_S0_S0_S0_S0_S0_PfS1_ffffffj5uint3jj";
        let ptx = format!(
            ".version 8.0\n.target sm_80\n.address_size 64\n\
             .visible .entry {mmvq_name}(\n\
               .param .u64 p0, .param .u64 p1, .param .u64 p2,\n\
               .param .align 8 .b8 p3[80], .param .u64 p4, .param .u32 p5,\n\
               .param .align 4 .b8 p6[12], .param .u32 p7, .param .u32 p8, .param .u32 p9,\n\
               .param .align 4 .b8 p10[12], .param .u32 p11, .param .u32 p12, .param .u32 p13,\n\
               .param .align 4 .b8 p14[12], .param .u32 p15, .param .u32 p16, .param .u32 p17,\n\
               .param .u32 p18\n\
             ) {{ ret; }}\n\
             .visible .entry {quant_name}(\n\
               .param .u64 q0, .param .u64 q1, .param .u64 q2, .param .u64 q3,\n\
               .param .u64 q4, .param .u64 q5, .param .u64 q6, .param .u32 q7,\n\
               .param .align 4 .b8 q8[12]\n\
             ) {{ ret; }}\n\
             .visible .entry {ft_name}(\n\
               .param .u64 f0, .param .u64 f1, .param .u64 f2, .param .u64 f3,\n\
               .param .u64 f4, .param .u64 f5, .param .u64 f6, .param .u64 f7,\n\
               .param .u64 f8, .param .f32 f9, .param .f32 f10, .param .f32 f11,\n\
               .param .f32 f12, .param .f32 f13, .param .f32 f14, .param .u32 f15,\n\
               .param .align 4 .b8 f16[12], .param .u32 f17, .param .u32 f18\n\
             ) {{ ret; }}\n"
        );
        let module = ctx.load_module(ptx.as_bytes()).unwrap();
        let f_mmvq = module.get_function(mmvq_name).unwrap();
        let f_quant = module.get_function(quant_name).unwrap();
        let f_ft = module.get_function(ft_name).unwrap();

        let vy_alias = 0x700_0000u64;
        let glu_dst = 0x600_0000u64;
        let down_dst = 0x620_0000u64;
        let mut u3_one = [0u8; 12];
        u3_one[8..12].copy_from_slice(&1u32.to_le_bytes());

        let mut glu_fus = [0u8; 80];
        glu_fus[8..16].copy_from_slice(&0x200_0000u64.to_le_bytes()); // gate_ptr
        glu_fus[40..44].copy_from_slice(&2u32.to_le_bytes()); // SwiGLU
        let srow_up = 896u32 / 32;
        let z32 = 0u32.to_le_bytes();
        let up_ka = pack_kernargs(
            &f_mmvq.metadata,
            &[
                &0x100_0000u64.to_le_bytes(),
                &vy_alias.to_le_bytes(),
                &0u64.to_le_bytes(),
                &glu_fus,
                &glu_dst.to_le_bytes(),
                &896u32.to_le_bytes(),
                &u3_one,
                &srow_up.to_le_bytes(),
                &srow_up.to_le_bytes(),
                &256u32.to_le_bytes(),
                &u3_one,
                &z32,
                &z32,
                &z32,
                &u3_one,
                &z32,
                &z32,
                &z32,
                &z32,
            ],
        )
        .unwrap();

        let q_ka = pack_kernargs(
            &f_quant.metadata,
            &[
                &glu_dst.to_le_bytes(),
                &vy_alias.to_le_bytes(),
                &256u64.to_le_bytes(),
                &256u64.to_le_bytes(),
                &256u64.to_le_bytes(),
                &256u64.to_le_bytes(),
                &256u64.to_le_bytes(),
                &1u32.to_le_bytes(),
                &u3_one,
            ],
        )
        .unwrap();

        let srow_dn = 256u32 / 32;
        let dn_ka = pack_kernargs(
            &f_mmvq.metadata,
            &[
                &0x300_0000u64.to_le_bytes(),
                &vy_alias.to_le_bytes(),
                &0u64.to_le_bytes(),
                &[0u8; 80],
                &down_dst.to_le_bytes(),
                &256u32.to_le_bytes(),
                &u3_one,
                &srow_dn.to_le_bytes(),
                &srow_dn.to_le_bytes(),
                &896u32.to_le_bytes(),
                &u3_one,
                &z32,
                &z32,
                &z32,
                &u3_one,
                &z32,
                &z32,
                &z32,
                &z32,
            ],
        )
        .unwrap();

        let z64 = 0u64.to_le_bytes();
        let ft_ka = pack_kernargs(
            &f_ft.metadata,
            &[
                &0x540_0000u64.to_le_bytes(),
                &0x550_0000u64.to_le_bytes(),
                &0x560_0000u64.to_le_bytes(),
                &z64,
                &z64,
                &z64,
                &z64,
                &vy_alias.to_le_bytes(), // overwrites vy_alias cleanly (64 * 2 * 4 = 512B >= 288B)
                &z64,
                &0.125f32.to_le_bytes(),
                &0.0f32.to_le_bytes(),
                &0.0f32.to_le_bytes(),
                &0.0f32.to_le_bytes(),
                &0.0f32.to_le_bytes(),
                &0.0f32.to_le_bytes(),
                &64u32.to_le_bytes(),
                &u3_one,
                &2u32.to_le_bytes(),
                &1u32.to_le_bytes(),
            ],
        )
        .unwrap();

        let mut g = ExecutionGraph::new();
        let n0 = g.add_kernel_node(&f_mmvq, [256, 1, 1], [32, 4, 1], 0, up_ka, &[]).unwrap();
        let n1 = g.add_kernel_node(&f_quant, [1, 1, 1], [256, 1, 1], 0, q_ka, &[n0]).unwrap();
        let n2 = g.add_kernel_node(&f_mmvq, [896, 1, 1], [32, 4, 1], 0, dn_ka, &[n1]).unwrap();
        g.add_kernel_node(&f_ft, [2, 1, 1], [64, 1, 1], 0, ft_ka, &[n2]).unwrap();

        let _glu_on = EnvVarGuard::set("AMDA_ENABLE_MMVQ_GLU_Q8_1", "1");
        let exec = ctx.instantiate_graph(&g).unwrap();
        assert_eq!(exec.fused_pairs(), 1, "mmvq_glu + quantize_q8_1 must fuse via alt_vy_scratch when fattn_tile overwrites vy_alias");
        assert_eq!(exec.step_count(), 3, "4 nodes collapse to [amda_ggml_mmvq_glu_q8_1_q4_0, down, fattn_tile]");

        ctx.launch_graph(&exec, None).unwrap();
        ctx.synchronize().unwrap();
        let dispatched = rec.dispatched.lock().unwrap().clone();
        assert_eq!(dispatched.len(), 2);
        assert_eq!(dispatched[0].0, "amda_ggml_mmvq_glu_q8_1_q4_0");
        assert_eq!(dispatched[1].0, "amda_ggml_mmvq_w64_q4_0");

        let mut glu_ka_live = [0u8; 64];
        let mut dn_ka_live = [0u8; 112];
        mock.copy_dtoh(0, &mut glu_ka_live, dispatched[0].1).unwrap();
        mock.copy_dtoh(0, &mut dn_ka_live, dispatched[1].1).unwrap();
        let alt_vy_glu = u64::from_le_bytes(glu_ka_live[32..40].try_into().unwrap());
        let alt_vy_dn = u64::from_le_bytes(dn_ka_live[8..16].try_into().unwrap());
        assert_eq!(alt_vy_glu, alt_vy_dn);
        assert_ne!(alt_vy_glu, vy_alias);
        assert_ne!(alt_vy_glu, 0);

        drop(exec);
        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn m6_ggml_rope_qk_set_rows_v_fuses_with_pooled_kv_and_distinct_row_indices() {
        use amda_hal::DeviceBackend;
        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx942));
        let rec = RecordingNativeBackend::new(Arc::clone(&mock), 0x9500_0000);
        let rt = Runtime::with_backend(Arc::clone(&rec) as Arc<dyn amda_hal::DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();
        ctx.set_force_mmvq_fastpath(true);

        let rope_q_name = "_Z9rope_neoxILb1ELb0EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib";
        let rope_k_name = "_Z9rope_neoxILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib";
        let set_rows_name = "_Z10k_set_rowsIfl6__halfEvPKfPKlPcmmmmmmmmmmm";
        let ptx = format!(
            ".version 8.0\n.target sm_80\n.address_size 64\n\
             .visible .entry {rope_q_name}(\n\
               .param .u64 r0, .param .u64 r1, .param .u32 r2, .param .u32 r3,\n\
               .param .u32 r4, .param .u32 r5, .param .u32 r6, .param .u32 r7,\n\
               .param .u32 r8, .param .u32 r9, .param .u32 r10, .param .u32 r11,\n\
               .param .u32 r12, .param .u64 r13, .param .f32 r14, .param .f32 r15,\n\
               .param .f32 r16, .param .align 4 .b8 r17[8], .param .f32 r18,\n\
               .param .u64 r19, .param .u64 r20, .param .u32 r21, .param .u8 r22\n\
             ) {{ ret; }}\n\
             .visible .entry {rope_k_name}(\n\
               .param .u64 r0, .param .u64 r1, .param .u32 r2, .param .u32 r3,\n\
               .param .u32 r4, .param .u32 r5, .param .u32 r6, .param .u32 r7,\n\
               .param .u32 r8, .param .u32 r9, .param .u32 r10, .param .u32 r11,\n\
               .param .u32 r12, .param .u64 r13, .param .f32 r14, .param .f32 r15,\n\
               .param .f32 r16, .param .align 4 .b8 r17[8], .param .f32 r18,\n\
               .param .u64 r19, .param .u64 r20, .param .u32 r21, .param .u8 r22\n\
             ) {{ ret; }}\n\
             .visible .entry {set_rows_name}(\n\
               .param .u64 s0, .param .u64 s1, .param .u64 s2, .param .u64 s3,\n\
               .param .u64 s4, .param .u64 s5, .param .u64 s6, .param .u64 s7,\n\
               .param .u64 s8, .param .u64 s9, .param .u64 s10, .param .u64 s11,\n\
               .param .u64 s12, .param .u64 s13, .param .u64 s14, .param .u64 s15,\n\
               .param .u64 s16, .param .align 4 .b8 s17[12], .param .align 4 .b8 s18[12], .param .u64 s19,\n\
               .param .u64 s20, .param .u64 s21\n\
             ) {{ ret; }}\n"
        );
        let module = ctx.load_module(ptx.as_bytes()).unwrap();
        let f_rq = module.get_function(rope_q_name).unwrap();
        let f_rk = module.get_function(rope_k_name).unwrap();
        let f_sr = module.get_function(set_rows_name).unwrap();

        let kv_pool = ctx.alloc(16_384).unwrap();
        let d_pos = ctx.alloc(16).unwrap();
        let k_row_idx = ctx.alloc(16).unwrap();
        let v_row_idx = ctx.alloc(16).unwrap();
        let q_src = 0x500_0000u64;
        let q_dst = 0x540_0000u64;
        let k_src = 0x510_0000u64;
        let k_dst = kv_pool;
        let v_src = 0x520_0000u64;
        let v_dst = kv_pool + 8192; // same pooled allocation, >= 4096B apart

        let rq_ka = pack_kernargs(
            &f_rq.metadata,
            &[
                &q_src.to_le_bytes(),
                &q_dst.to_le_bytes(),
                &64u32.to_le_bytes(),
                &14u32.to_le_bytes(),
                &1u32.to_le_bytes(),
                &64u32.to_le_bytes(),
                &(14u32 * 64).to_le_bytes(),
                &(14u32 * 64).to_le_bytes(),
                &64u32.to_le_bytes(),
                &(14u32 * 64).to_le_bytes(),
                &(14u32 * 64).to_le_bytes(),
                &64u32.to_le_bytes(),
                &0u32.to_le_bytes(),
                &d_pos.to_le_bytes(),
                &1.0f32.to_le_bytes(),
                &0.0f32.to_le_bytes(),
                &1.0f32.to_le_bytes(),
                &[0u8; 8],
                &0.5f32.to_le_bytes(),
                &0u64.to_le_bytes(),
                &0u64.to_le_bytes(),
                &0u32.to_le_bytes(),
                &[1u8],
            ],
        )
        .unwrap();
        let rk_ka = pack_kernargs(
            &f_rk.metadata,
            &[
                &k_src.to_le_bytes(),
                &k_dst.to_le_bytes(),
                &64u32.to_le_bytes(),
                &2u32.to_le_bytes(),
                &1u32.to_le_bytes(),
                &64u32.to_le_bytes(),
                &(2u32 * 64).to_le_bytes(),
                &(2u32 * 64).to_le_bytes(),
                &64u32.to_le_bytes(),
                &(2u32 * 64).to_le_bytes(),
                &(2u32 * 64).to_le_bytes(),
                &64u32.to_le_bytes(),
                &0u32.to_le_bytes(),
                &d_pos.to_le_bytes(),
                &1.0f32.to_le_bytes(),
                &0.0f32.to_le_bytes(),
                &1.0f32.to_le_bytes(),
                &[0u8; 8],
                &0.5f32.to_le_bytes(),
                &0u64.to_le_bytes(),
                &k_row_idx.to_le_bytes(),
                &256u32.to_le_bytes(),
                &[1u8],
            ],
        )
        .unwrap();
        let mut u3_64 = [0u8; 12];
        u3_64[8..12].copy_from_slice(&64u32.to_le_bytes());
        let mut u3_2 = [0u8; 12];
        u3_2[8..12].copy_from_slice(&2u32.to_le_bytes());
        let sr_ka = pack_kernargs(
            &f_sr.metadata,
            &[
                &v_src.to_le_bytes(),
                &v_row_idx.to_le_bytes(),
                &v_dst.to_le_bytes(),
                &128u64.to_le_bytes(),
                &1u64.to_le_bytes(),
                &1u64.to_le_bytes(),
                &1u64.to_le_bytes(),
                &1u64.to_le_bytes(),
                &64u64.to_le_bytes(),
                &128u64.to_le_bytes(),
                &128u64.to_le_bytes(),
                &1u64.to_le_bytes(),
                &1u64.to_le_bytes(),
                &1u64.to_le_bytes(),
                &256u64.to_le_bytes(), // s1 == rk.set_rows_stride
                &1u64.to_le_bytes(),
                &1u64.to_le_bytes(),
                &u3_64,
                &u3_2,
                &256u64.to_le_bytes(),
                &256u64.to_le_bytes(),
                &256u64.to_le_bytes(),
            ],
        )
        .unwrap();

        let mut g = ExecutionGraph::new();
        let n0 = g.add_kernel_node(&f_rq, [14, 1, 1], [1, 32, 1], 0, rq_ka, &[]).unwrap();
        let n1 = g.add_kernel_node(&f_rk, [2, 1, 1], [1, 32, 1], 0, rk_ka, &[n0]).unwrap();
        g.add_kernel_node(&f_sr, [1, 1, 1], [256, 1, 1], 0, sr_ka, &[n1]).unwrap();

        let exec = ctx.instantiate_graph(&g).unwrap();
        assert_eq!(exec.fused_pairs(), 2, "RoPE(Q) + RoPE_SetRows(K) + k_set_rows(V) must fuse into 1 step even with pooled KV + distinct row_indices");
        assert_eq!(exec.step_count(), 1);

        ctx.launch_graph(&exec, None).unwrap();
        ctx.synchronize().unwrap();
        let dispatched = rec.dispatched.lock().unwrap().clone();
        assert_eq!(dispatched.len(), 1);
        assert_eq!(dispatched[0].0, "amda_ggml_rope_qk_set_rows_v");

        let mut live_ka = [0u8; 116];
        mock.copy_dtoh(0, &mut live_ka, dispatched[0].1).unwrap();
        assert_eq!(u64::from_le_bytes(live_ka[24..32].try_into().unwrap()), k_dst);
        assert_eq!(u64::from_le_bytes(live_ka[40..48].try_into().unwrap()), v_dst);
        assert_eq!(u64::from_le_bytes(live_ka[56..64].try_into().unwrap()), k_row_idx);
        assert_eq!(u64::from_le_bytes(live_ka[64..72].try_into().unwrap()), v_row_idx);

        drop(exec);
        ctx.free(v_row_idx).unwrap();
        ctx.free(k_row_idx).unwrap();
        ctx.free(d_pos).unwrap();
        ctx.free(kv_pool).unwrap();
        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn m7_ggml_mmq_interception_and_stream_k_fixup_elision() {
        use amda_elf::{parse_hsaco, KernelMetadata};
        use amda_hal::{
            AqlPacketType, CodeObjectId, DeviceBackend, DeviceInfo, HalError, KernelDispatchPacket,
            KernelHandle, QueueId, SignalId,
        };
        use std::collections::HashMap;
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
        use std::sync::Mutex;

        type DispatchedLaunch = (String, [u32; 3], [u16; 3]);

        struct MmqRecordingBackend {
            inner: Arc<MockBackend>,
            next_id: AtomicU64,
            native_objs: Mutex<HashMap<u64, Vec<(u64, KernelMetadata)>>>,
            native_kernels: Mutex<HashMap<u64, KernelMetadata>>,
            dispatched: Mutex<Vec<DispatchedLaunch>>,
            mock_launches: AtomicUsize,
        }

        impl DeviceBackend for MmqRecordingBackend {
            fn devices(&self) -> &[DeviceInfo] {
                self.inner.devices()
            }
            fn alloc_vram(&self, d: usize, sz: usize, al: usize) -> Result<u64, HalError> {
                self.inner.alloc_vram(d, sz, al)
            }
            fn free_vram(&self, d: usize, ptr: u64) -> Result<(), HalError> {
                self.inner.free_vram(d, ptr)
            }
            fn register_userptr(&self, d: usize, p: *mut u8, sz: usize) -> Result<u64, HalError> {
                self.inner.register_userptr(d, p, sz)
            }
            fn unregister_userptr(&self, d: usize, gp: u64) -> Result<(), HalError> {
                self.inner.unregister_userptr(d, gp)
            }
            fn copy_htod(&self, d: usize, dst: u64, src: &[u8]) -> Result<(), HalError> {
                self.inner.copy_htod(d, dst, src)
            }
            fn copy_dtoh(&self, d: usize, dst: &mut [u8], src: u64) -> Result<(), HalError> {
                self.inner.copy_dtoh(d, dst, src)
            }
            fn copy_dtod(&self, d: usize, dst: u64, src: u64, len: usize) -> Result<(), HalError> {
                self.inner.copy_dtod(d, dst, src, len)
            }
            fn create_queue(&self, d: usize, sz: usize) -> Result<QueueId, HalError> {
                self.inner.create_queue(d, sz)
            }
            fn destroy_queue(&self, q: QueueId) -> Result<(), HalError> {
                self.inner.destroy_queue(q)
            }
            fn create_signal(&self, init: i64) -> Result<SignalId, HalError> {
                self.inner.create_signal(init)
            }
            fn destroy_signal(&self, s: SignalId) -> Result<(), HalError> {
                self.inner.destroy_signal(s)
            }
            fn signal_load(&self, s: SignalId) -> Result<i64, HalError> {
                self.inner.signal_load(s)
            }
            fn signal_store(&self, s: SignalId, v: i64) -> Result<(), HalError> {
                self.inner.signal_store(s, v)
            }
            fn signal_wait(&self, s: SignalId, exp: i64) -> Result<(), HalError> {
                self.inner.signal_wait(s, exp)
            }
            fn load_code_object(&self, d: usize, hsaco: &[u8]) -> Result<CodeObjectId, HalError> {
                let parsed = parse_hsaco(hsaco).map_err(|e| HalError::InvalidCodeObject(e.to_string()))?;
                if parsed.amda_ir_payload.is_some() {
                    return self.inner.load_code_object(d, hsaco);
                }
                let oid = self.next_id.fetch_add(1, Ordering::Relaxed);
                let mut list = Vec::with_capacity(parsed.kernels.len());
                let mut nk = self.native_kernels.lock().unwrap();
                for km in parsed.kernels {
                    let kid = self.next_id.fetch_add(1, Ordering::Relaxed);
                    nk.insert(kid, km.clone());
                    list.push((kid, km));
                }
                self.native_objs.lock().unwrap().insert(oid, list);
                Ok(CodeObjectId(oid))
            }
            fn unload_code_object(&self, obj: CodeObjectId) -> Result<(), HalError> {
                if let Some(list) = self.native_objs.lock().unwrap().remove(&obj.0) {
                    let mut nk = self.native_kernels.lock().unwrap();
                    for (kid, _) in list {
                        nk.remove(&kid);
                    }
                    return Ok(());
                }
                self.inner.unload_code_object(obj)
            }
            fn get_kernel(
                &self,
                obj: CodeObjectId,
                name: &str,
            ) -> Result<(KernelHandle, KernelMetadata), HalError> {
                if let Some(list) = self.native_objs.lock().unwrap().get(&obj.0) {
                    for (kid, km) in list {
                        if km.name == name {
                            return Ok((KernelHandle(*kid), km.clone()));
                        }
                    }
                    return Err(HalError::KernelNotFound(name.to_owned()));
                }
                self.inner.get_kernel(obj, name)
            }
            fn submit_aql_packet(&self, q: QueueId, pkt_bytes: &[u8; 64]) -> Result<(), HalError> {
                let (pt, _, _, _) =
                    amda_hal::decode_aql_header(u16::from_le_bytes([pkt_bytes[0], pkt_bytes[1]]));
                if pt == AqlPacketType::KernelDispatch as u8 {
                    let pkt = KernelDispatchPacket::from_bytes(pkt_bytes);
                    if let Some(km) = self.native_kernels.lock().unwrap().get(&pkt.kernel_object) {
                        self.dispatched.lock().unwrap().push((
                            km.name.clone(),
                            [pkt.grid_size_x, pkt.grid_size_y, pkt.grid_size_z],
                            [
                                pkt.workgroup_size_x,
                                pkt.workgroup_size_y,
                                pkt.workgroup_size_z,
                            ],
                        ));
                        if pkt.completion_signal != 0 {
                            self.signal_store(SignalId(pkt.completion_signal), 0)?;
                        }
                        return Ok(());
                    }
                    self.mock_launches.fetch_add(1, Ordering::Relaxed);
                }
                self.inner.submit_aql_packet(q, pkt_bytes)
            }
        }

        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx942));
        let rec = Arc::new(MmqRecordingBackend {
            inner: mock,
            next_id: AtomicU64::new(0xA000_0000),
            native_objs: Mutex::new(HashMap::new()),
            native_kernels: Mutex::new(HashMap::new()),
            dispatched: Mutex::new(Vec::new()),
            mock_launches: AtomicUsize::new(0),
        });
        let rt = Runtime::with_backend(Arc::clone(&rec) as Arc<dyn DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();
        ctx.set_force_mmq_fastpath(true);
        ctx.set_force_mmq_fastpath(true);

        let mmq_unfused = "_Z9mul_mat_qIL9ggml_type2ELi64ELb0EL9ggml_prec0ELb0ELb1EL14mmq_iter_order0EEvPKcS3_PKiS6_PK25ggml_cuda_mm_id_tile_specPfSB_PKf11ggml_glu_opfff";
        let mmq_glu = "_Z9mul_mat_qIL9ggml_type2ELi64ELb0EL9ggml_prec0ELb1ELb1EL14mmq_iter_order0EEvPKcS3_PKiS6_PK25ggml_cuda_mm_id_tile_specPfSB_PKf11ggml_glu_opfff";
        let fixup_sym = "_Z24mul_mat_q_stream_k_fixupIL9ggml_type2ELi64EEvPKiPK25ggml_cuda_mm_id_tile_specPfS6_j";

        let ptx = format!(
            ".version 8.0\n.target sm_80\n.address_size 64\n\
             .visible .entry {mmq_unfused}(\n\
               .param .u64 p0, .param .u64 p1, .param .u64 p2, .param .u64 p3, .param .u64 p4,\n\
               .param .u64 p5, .param .u64 p6, .param .u64 p7, .param .u32 p8, .param .f32 p9,\n\
               .param .u64 p10, .param .u64 p11,\n\
               .param .align 4 .b8 p12[12], .param .s32 p13, .param .s32 p14, .param .s32 p15, .param .s32 p16, .param .s32 p17,\n\
               .param .align 4 .b8 p18[12], .param .align 4 .b8 p19[12], .param .s32 p20, .param .s32 p21, .param .s32 p22,\n\
               .param .align 4 .b8 p23[12], .param .align 4 .b8 p24[12], .param .s32 p25, .param .s32 p26, .param .s32 p27,\n\
               .param .align 4 .b8 p28[12], .param .align 4 .b8 p29[12]\n\
             ) {{ ret; }}\n\
             .visible .entry {mmq_glu}(\n\
               .param .u64 p0, .param .u64 p1, .param .u64 p2, .param .u64 p3, .param .u64 p4,\n\
               .param .u64 p5, .param .u64 p6, .param .u64 p7, .param .u32 p8, .param .f32 p9,\n\
               .param .u64 p10, .param .u64 p11,\n\
               .param .align 4 .b8 p12[12], .param .s32 p13, .param .s32 p14, .param .s32 p15, .param .s32 p16, .param .s32 p17,\n\
               .param .align 4 .b8 p18[12], .param .align 4 .b8 p19[12], .param .s32 p20, .param .s32 p21, .param .s32 p22,\n\
               .param .align 4 .b8 p23[12], .param .align 4 .b8 p24[12], .param .s32 p25, .param .s32 p26, .param .s32 p27,\n\
               .param .align 4 .b8 p28[12], .param .align 4 .b8 p29[12]\n\
             ) {{ ret; }}\n\
             .visible .entry {fixup_sym}(\n\
               .param .u64 p0, .param .u64 p1, .param .u64 p2, .param .u64 p3,\n\
               .param .u32 p4, .param .u32 p5, .param .u32 p6, .param .u32 p7,\n\
               .param .u32 p8, .param .u32 p9, .param .u32 p10, .param .u32 p11,\n\
               .param .u32 p12, .param .u32 p13\n\
             ) {{ ret; }}\n"
        );
        let module = ctx.load_module(ptx.as_bytes()).unwrap();
        let f_unfused = module.get_function(mmq_unfused).unwrap();
        let f_glu = module.get_function(mmq_glu).unwrap();
        let f_fixup = module.get_function(fixup_sym).unwrap();
        assert!(f_unfused.mmq_symbol.is_some());
        assert!(f_glu.mmq_symbol.is_some());
        assert!(f_fixup.is_mmq_fixup);

        let x_ptr = ctx.alloc(1024 * 64).unwrap();
        let gate_ptr = ctx.alloc(1024 * 64).unwrap();
        let y_ptr = ctx.alloc(512 * 144).unwrap();
        let dst_ptr = ctx.alloc(1024 * 512 * 4).unwrap();
        let fixup_ptr = ctx.alloc(4096).unwrap();

        let make_mmq_args = |has_gate: bool, ncols_dst: u32, nrows_x: u32, tmp_fixup: u64| {
            let mut u3_one = [0u8; 12];
            u3_one[8..12].copy_from_slice(&1u32.to_le_bytes());
            let mut u3_kblk = [0u8; 12];
            u3_kblk[8..12].copy_from_slice(&(128u32).to_le_bytes());
            let stride_x = 128u32;
            let glu_op = if has_gate { 2u32 } else { 0u32 };
            let xg = if has_gate { gate_ptr } else { 0u64 };
            let zero64 = 0u64.to_le_bytes();
            let zero32 = 0u32.to_le_bytes();
            pack_kernargs(
                &f_unfused.metadata,
                &[
                    &x_ptr.to_le_bytes(),
                    &xg.to_le_bytes(),
                    &y_ptr.to_le_bytes(),
                    &zero64,
                    &zero64,
                    &dst_ptr.to_le_bytes(),
                    &tmp_fixup.to_le_bytes(),
                    &zero64,
                    &glu_op.to_le_bytes(),
                    &0.0f32.to_le_bytes(),
                    &zero64,
                    &zero64,
                    &u3_kblk,
                    &nrows_x.to_le_bytes(),
                    &ncols_dst.to_le_bytes(),
                    &stride_x.to_le_bytes(),
                    &ncols_dst.to_le_bytes(),
                    &nrows_x.to_le_bytes(),
                    &u3_one,
                    &u3_one,
                    &zero32,
                    &zero32,
                    &zero32,
                    &u3_one,
                    &u3_one,
                    &zero32,
                    &zero32,
                    &zero32,
                    &u3_one,
                    &u3_one,
                ],
            )
            .unwrap()
        };

        // 1. Eager interception across T64x32 + paired fixup elision + T128x64 + GluT64x64
        let ka_t64 = make_mmq_args(false, 128, 512, fixup_ptr);
        let ka_t128 = make_mmq_args(false, 512, 1024, 0);
        let ka_glu = make_mmq_args(true, 128, 512, 0);
        let ka_fixup = pack_kernargs(
            &f_fixup.metadata,
            &[
                &0u64.to_le_bytes(),
                &0u64.to_le_bytes(),
                &dst_ptr.to_le_bytes(),
                &fixup_ptr.to_le_bytes(),
                &128u32.to_le_bytes(),
                &1u32.to_le_bytes(),
                &1u32.to_le_bytes(),
                &1u32.to_le_bytes(),
                &0u32.to_le_bytes(),
                &0u32.to_le_bytes(),
                &0u32.to_le_bytes(),
                &0u32.to_le_bytes(),
                &0u32.to_le_bytes(),
                &0u32.to_le_bytes(),
            ],
        )
        .unwrap();

        let to_slices = |buf: &[u8], meta: &KernelMetadata| -> Vec<Vec<u8>> {
            meta.args
                .iter()
                .map(|a| buf[a.offset as usize..a.offset as usize + a.size as usize].to_vec())
                .collect()
        };
        let s_t64 = to_slices(&ka_t64, &f_unfused.metadata);
        let r_t64: Vec<&[u8]> = s_t64.iter().map(Vec::as_slice).collect();
        ctx.launch_kernel(&f_unfused, [64, 1, 1], [256, 1, 1], 0, None, &r_t64)
            .unwrap();

        let s_fix = to_slices(&ka_fixup, &f_fixup.metadata);
        let r_fix: Vec<&[u8]> = s_fix.iter().map(Vec::as_slice).collect();
        // Paired fixup must be elided (no mock launch!)
        ctx.launch_kernel(&f_fixup, [16, 1, 1], [256, 1, 1], 0, None, &r_fix)
            .unwrap();
        assert_eq!(rec.mock_launches.load(Ordering::Relaxed), 0);

        let s_t128 = to_slices(&ka_t128, &f_unfused.metadata);
        let r_t128: Vec<&[u8]> = s_t128.iter().map(Vec::as_slice).collect();
        ctx.launch_kernel(&f_unfused, [128, 1, 1], [256, 1, 1], 0, None, &r_t128)
            .unwrap();

        let s_glu = to_slices(&ka_glu, &f_glu.metadata);
        let r_glu: Vec<&[u8]> = s_glu.iter().map(Vec::as_slice).collect();
        ctx.launch_kernel(&f_glu, [64, 1, 1], [256, 1, 1], 0, None, &r_glu)
            .unwrap();
        ctx.synchronize().unwrap();

        {
            let mut disp = rec.dispatched.lock().unwrap();
            assert_eq!(disp.len(), 3);
            assert_eq!(disp[0].0, "amda_ggml_mmq_t64x32_q4_0");
            assert_eq!(disp[1].0, "amda_ggml_mmq_t64x64_q4_0");
            assert_eq!(disp[2].0, "amda_ggml_mmq_glu_t64x64_q4_0");
            disp.clear();
        }

        // 2. CUDA Graph lowering + paired stream-K fixup elision + Split-K GPU memset + exec_update
        let mut g = ExecutionGraph::new();
        let n0 = g
            .add_kernel_node(&f_unfused, [64, 1, 1], [256, 1, 1], 0, ka_t64.clone(), &[])
            .unwrap();
        let n1 = g
            .add_kernel_node(&f_fixup, [16, 1, 1], [256, 1, 1], 0, ka_fixup.clone(), &[n0])
            .unwrap();
        g.add_kernel_node(&f_glu, [64, 1, 1], [256, 1, 1], 0, ka_glu.clone(), &[n1])
            .unwrap();

        let exec = ctx.instantiate_graph(&g).unwrap();
        assert_eq!(exec.fused_pairs(), 1, "paired mul_mat_q_stream_k_fixup must be elided");
        assert_eq!(
            exec.step_count(),
            3,
            "512x128 (n_chunks=32 >= 16) emits Split-K memset + T64x32 + GluT64x64"
        );

        ctx.launch_graph(&exec, None).unwrap();
        ctx.synchronize().unwrap();
        {
            let mut disp = rec.dispatched.lock().unwrap();
            assert_eq!(disp.len(), 2);
            assert_eq!(disp[0].0, "amda_ggml_mmq_t64x32_q4_0");
            assert_eq!(disp[0].1, [8 * 256, 4, 4]);
            assert_eq!(disp[1].0, "amda_ggml_mmq_glu_t64x64_q4_0");
            assert_eq!(rec.mock_launches.load(Ordering::Relaxed), 0);
            disp.clear();
        }

        // In-place exec_update within same tile variant (ncols_dst 128 -> 64)
        let mut g_upd = ExecutionGraph::new();
        let u0 = g_upd
            .add_kernel_node(
                &f_unfused,
                [64, 1, 1],
                [256, 1, 1],
                0,
                make_mmq_args(false, 64, 512, fixup_ptr),
                &[],
            )
            .unwrap();
        let u1 = g_upd
            .add_kernel_node(&f_fixup, [16, 1, 1], [256, 1, 1], 0, ka_fixup.clone(), &[u0])
            .unwrap();
        g_upd
            .add_kernel_node(&f_glu, [64, 1, 1], [256, 1, 1], 0, ka_glu.clone(), &[u1])
            .unwrap();
        assert!(ctx.try_update_graph_in_place(&exec, &g_upd).unwrap());
        ctx.launch_graph(&exec, None).unwrap();
        ctx.synchronize().unwrap();
        {
            let mut disp = rec.dispatched.lock().unwrap();
            assert_eq!(disp.len(), 2);
            assert_eq!(disp[0].0, "amda_ggml_mmq_t64x32_q4_0");
            // 512/64 = 8 M-tiles, 64/32 = 2 N-tiles, split_k = 4 => AQL grid_size = [8*256, 2, 4]
            assert_eq!(disp[0].1, [8 * 256, 2, 4]);
            disp.clear();
        }

        // Variant-switch update (T64x32 -> T64x64) cleanly reports false for re-instantiate
        let mut g_big = ExecutionGraph::new();
        let b0 = g_big
            .add_kernel_node(&f_unfused, [128, 1, 1], [256, 1, 1], 0, ka_t128, &[])
            .unwrap();
        let b1 = g_big
            .add_kernel_node(&f_fixup, [16, 1, 1], [256, 1, 1], 0, ka_fixup, &[b0])
            .unwrap();
        g_big
            .add_kernel_node(&f_glu, [64, 1, 1], [256, 1, 1], 0, ka_glu, &[b1])
            .unwrap();
        assert!(!ctx.try_update_graph_in_place(&exec, &g_big).unwrap());

        drop(exec);
        ctx.free(fixup_ptr).unwrap();
        ctx.free(dst_ptr).unwrap();
        ctx.free(y_ptr).unwrap();
        ctx.free(gate_ptr).unwrap();
        ctx.free(x_ptr).unwrap();
        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn m7_ggml_prefill_graph_fattn_dup_qmmq_and_glu_swiglu_fusion() {
        use amda_elf::{parse_hsaco, KernelMetadata};
        use amda_hal::{AqlPacketType, CodeObjectId, DeviceBackend, HalError, KernelDispatchPacket, KernelHandle, QueueId, SignalId};
        use std::collections::HashMap;
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
        use std::sync::Mutex;

        struct PrefillRecBackend {
            inner: Arc<MockBackend>,
            next_id: AtomicU64,
            native_objs: Mutex<HashMap<u64, Vec<(u64, KernelMetadata)>>>,
            native_kernels: Mutex<HashMap<u64, KernelMetadata>>,
            dispatched: Mutex<Vec<(String, [u32; 3], u64)>>,
            mock_launches: AtomicUsize,
        }
        impl DeviceBackend for PrefillRecBackend {
            fn devices(&self) -> &[amda_hal::DeviceInfo] { self.inner.devices() }
            fn alloc_vram(&self, d: usize, sz: usize, al: usize) -> Result<u64, HalError> { self.inner.alloc_vram(d, sz, al) }
            fn free_vram(&self, d: usize, ptr: u64) -> Result<(), HalError> { self.inner.free_vram(d, ptr) }
            fn register_userptr(&self, d: usize, p: *mut u8, sz: usize) -> Result<u64, HalError> { self.inner.register_userptr(d, p, sz) }
            fn unregister_userptr(&self, d: usize, gp: u64) -> Result<(), HalError> { self.inner.unregister_userptr(d, gp) }
            fn copy_htod(&self, d: usize, dst: u64, src: &[u8]) -> Result<(), HalError> { self.inner.copy_htod(d, dst, src) }
            fn copy_dtoh(&self, d: usize, dst: &mut [u8], src: u64) -> Result<(), HalError> { self.inner.copy_dtoh(d, dst, src) }
            fn copy_dtod(&self, d: usize, dst: u64, src: u64, len: usize) -> Result<(), HalError> { self.inner.copy_dtod(d, dst, src, len) }
            fn create_queue(&self, d: usize, sz: usize) -> Result<QueueId, HalError> { self.inner.create_queue(d, sz) }
            fn destroy_queue(&self, q: QueueId) -> Result<(), HalError> { self.inner.destroy_queue(q) }
            fn create_signal(&self, init: i64) -> Result<SignalId, HalError> { self.inner.create_signal(init) }
            fn destroy_signal(&self, s: SignalId) -> Result<(), HalError> { self.inner.destroy_signal(s) }
            fn signal_load(&self, s: SignalId) -> Result<i64, HalError> { self.inner.signal_load(s) }
            fn signal_store(&self, s: SignalId, v: i64) -> Result<(), HalError> { self.inner.signal_store(s, v) }
            fn signal_wait(&self, s: SignalId, exp: i64) -> Result<(), HalError> { self.inner.signal_wait(s, exp) }
            fn load_code_object(&self, d: usize, hsaco: &[u8]) -> Result<CodeObjectId, HalError> {
                let parsed = parse_hsaco(hsaco).map_err(|e| HalError::InvalidCodeObject(e.to_string()))?;
                if parsed.amda_ir_payload.is_some() {
                    return self.inner.load_code_object(d, hsaco);
                }
                let oid = self.next_id.fetch_add(1, Ordering::Relaxed);
                let mut list = Vec::with_capacity(parsed.kernels.len());
                let mut nk = self.native_kernels.lock().unwrap();
                for km in parsed.kernels {
                    let kid = self.next_id.fetch_add(1, Ordering::Relaxed);
                    nk.insert(kid, km.clone());
                    list.push((kid, km));
                }
                self.native_objs.lock().unwrap().insert(oid, list);
                Ok(CodeObjectId(oid))
            }
            fn unload_code_object(&self, obj: CodeObjectId) -> Result<(), HalError> {
                if let Some(list) = self.native_objs.lock().unwrap().remove(&obj.0) {
                    let mut nk = self.native_kernels.lock().unwrap();
                    for (kid, _) in list { nk.remove(&kid); }
                    return Ok(());
                }
                self.inner.unload_code_object(obj)
            }
            fn get_kernel(&self, obj: CodeObjectId, name: &str) -> Result<(KernelHandle, KernelMetadata), HalError> {
                if let Some(list) = self.native_objs.lock().unwrap().get(&obj.0) {
                    for (kid, km) in list {
                        if km.name == name { return Ok((KernelHandle(*kid), km.clone())); }
                    }
                    return Err(HalError::KernelNotFound(name.to_owned()));
                }
                self.inner.get_kernel(obj, name)
            }
            fn submit_aql_packet(&self, q: QueueId, pkt_bytes: &[u8; 64]) -> Result<(), HalError> {
                let (pt, _, _, _) = amda_hal::decode_aql_header(u16::from_le_bytes([pkt_bytes[0], pkt_bytes[1]]));
                if pt == AqlPacketType::KernelDispatch as u8 {
                    let pkt = KernelDispatchPacket::from_bytes(pkt_bytes);
                    if let Some(km) = self.native_kernels.lock().unwrap().get(&pkt.kernel_object) {
                        self.dispatched.lock().unwrap().push((
                            km.name.clone(),
                            [pkt.grid_size_x, pkt.grid_size_y, pkt.grid_size_z],
                            pkt.kernarg_address,
                        ));
                        if pkt.completion_signal != 0 {
                            self.signal_store(SignalId(pkt.completion_signal), 0)?;
                        }
                        return Ok(());
                    }
                    self.mock_launches.fetch_add(1, Ordering::Relaxed);
                }
                self.inner.submit_aql_packet(q, pkt_bytes)
            }
        }

        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx942));
        let rec = Arc::new(PrefillRecBackend {
            inner: mock,
            next_id: AtomicU64::new(0xB000_0000),
            native_objs: Mutex::new(HashMap::new()),
            native_kernels: Mutex::new(HashMap::new()),
            dispatched: Mutex::new(Vec::new()),
            mock_launches: AtomicUsize::new(0),
        });
        let rt = Runtime::with_backend(Arc::clone(&rec) as Arc<dyn DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();
        ctx.set_force_mmq_fastpath(true);

        let qmmq_sym = "_Z17quantize_mmq_q8_1IfL17mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvlllllji";
        let mmq_sym = "_Z9mul_mat_qIL9ggml_type2ELi64ELb0EL9ggml_prec0ELb0ELb0EL14mmq_iter_order0EEvPKcS3_PKiS6_PK25ggml_cuda_mm_id_tile_specPfSB_PKf11ggml_glu_opfff";
        let swiglu_sym = "_Z21unary_gated_op_kernelIL_ZL7op_silufEfEvPKT_S2_PS0_llll";
        let ft_sym = "_Z15flash_attn_tileILi64ELi64ELi32ELi1ELb0ELb0EL9ggml_type1ELS0_1ELb0ELb0EEvPKfPKvS3_S3_S3_PKiS5_PfP6float2fffifffi5uint3iiiiiiiiiiiiiliiiliiill";
        let fc_sym = "_Z26flash_attn_combine_resultsILi64EEvPKfPK6float2Pfi";
        let reader_sym = "_Z11extra_readerPf";

        let ptx = format!(
            ".version 8.0\n.target sm_80\n.address_size 64\n\
             .visible .entry {qmmq_sym}(\n\
               .param .u64 q0, .param .u64 q1, .param .u64 q2, .param .u64 q3,\n\
               .param .u64 q4, .param .u64 q5, .param .u64 q6, .param .u64 q7,\n\
               .param .u32 q8, .param .u32 q9\n\
             ) {{ ret; }}\n\
             .visible .entry {mmq_sym}(\n\
               .param .u64 p0, .param .u64 p1, .param .u64 p2, .param .u64 p3, .param .u64 p4,\n\
               .param .u64 p5, .param .u64 p6, .param .u64 p7, .param .u32 p8, .param .f32 p9,\n\
               .param .u64 p10, .param .u64 p11,\n\
               .param .align 4 .b8 p12[12], .param .s32 p13, .param .s32 p14, .param .s32 p15, .param .s32 p16, .param .s32 p17,\n\
               .param .align 4 .b8 p18[12], .param .align 4 .b8 p19[12], .param .s32 p20, .param .s32 p21, .param .s32 p22,\n\
               .param .align 4 .b8 p23[12], .param .align 4 .b8 p24[12], .param .s32 p25, .param .s32 p26, .param .s32 p27,\n\
               .param .align 4 .b8 p28[12], .param .align 4 .b8 p29[12]\n\
             ) {{ ret; }}\n\
             .visible .entry {swiglu_sym}(\n\
               .param .u64 s0, .param .u64 s1, .param .u64 s2,\n\
               .param .u64 s3, .param .u64 s4, .param .u64 s5, .param .u64 s6\n\
             ) {{ ret; }}\n\
             .visible .entry {ft_sym}(\n\
               .param .u64 a0, .param .u64 a1, .param .u64 a2, .param .u64 a3, .param .u64 a4,\n\
               .param .u64 a5, .param .u64 a6, .param .u64 a7, .param .u64 a8,\n\
               .param .f32 a9, .param .f32 a10, .param .f32 a11, .param .u32 a12,\n\
               .param .f32 a13, .param .f32 a14, .param .u32 a15, .param .align 4 .b8 a16[12],\n\
               .param .u32 a17, .param .u32 a18, .param .u32 a19, .param .u32 a20, .param .u32 a21,\n\
               .param .u32 a22, .param .u32 a23, .param .u32 a24, .param .u32 a25, .param .u32 a26,\n\
               .param .u32 a27, .param .u64 a28, .param .u32 a29, .param .u32 a30, .param .u64 a31,\n\
               .param .u32 a32, .param .u32 a33, .param .u32 a34, .param .u32 a35, .param .u64 a36,\n\
               .param .u64 a37, .param .u32 a38\n\
             ) {{ ret; }}\n\
             .visible .entry {fc_sym}(\n\
               .param .u64 c0, .param .u64 c1, .param .u64 c2, .param .u32 c3\n\
             ) {{ ret; }}\n\
             .visible .entry {reader_sym}(.param .u64 r0) {{ ret; }}\n"
        );
        let module = ctx.load_module(ptx.as_bytes()).unwrap();
        let f_qmmq = module.get_function(qmmq_sym).unwrap();
        let f_mmq = module.get_function(mmq_sym).unwrap();
        let f_swi = module.get_function(swiglu_sym).unwrap();
        let f_ft = module.get_function(ft_sym).unwrap();
        let f_fc = module.get_function(fc_sym).unwrap();
        let f_rd = module.get_function(reader_sym).unwrap();
        assert!(f_ft.fattn_tile_symbol.is_some());
        assert!(f_fc.is_fattn_combine);

        let b_norm = ctx.alloc(3584 * 128 * 4).unwrap();
        let b_vy = ctx.alloc(112 * 128 * 144).unwrap();
        let b_w_q = ctx.alloc(4096 * 128 * 18).unwrap();
        let b_w_k = ctx.alloc(4096 * 128 * 18).unwrap();
        let b_w_g = ctx.alloc(4096 * 128 * 18).unwrap();
        let b_w_u = ctx.alloc(4096 * 128 * 18).unwrap();
        let b_q = ctx.alloc(3584 * 128 * 4).unwrap();
        let b_k = ctx.alloc(3584 * 128 * 4).unwrap();
        let b_gate = ctx.alloc(3584 * 128 * 4).unwrap();
        let b_up = ctx.alloc(3584 * 128 * 4).unwrap();
        let b_glu = ctx.alloc(3584 * 128 * 4).unwrap();
        let b_parts = ctx.alloc(64 * 128 * 16 * 4 * 4).unwrap();
        let b_meta = ctx.alloc(64 * 128 * 16 * 8).unwrap();
        let b_attn = ctx.alloc(64 * 128 * 16 * 4).unwrap();
        let b_attn2 = ctx.alloc(64 * 128 * 16 * 4).unwrap();

        let make_qmmq_ka = || {
            pack_kernargs(
                &f_qmmq.metadata,
                &[
                    &b_norm.to_le_bytes(),
                    &0u64.to_le_bytes(),
                    &b_vy.to_le_bytes(),
                    &3584u64.to_le_bytes(),
                    &3584u64.to_le_bytes(),
                    &(3584u64 * 128).to_le_bytes(),
                    &0u64.to_le_bytes(),
                    &3584u64.to_le_bytes(),
                    &128u32.to_le_bytes(),
                    &1u32.to_le_bytes(),
                ],
            )
            .unwrap()
        };
        let make_mmq_ka = |w_ptr: u64, dst_ptr: u64| {
            let mut u3_one = [0u8; 12];
            u3_one[8..12].copy_from_slice(&1u32.to_le_bytes());
            let mut u3_kblk = [0u8; 12];
            u3_kblk[8..12].copy_from_slice(&112u32.to_le_bytes());
            let z64 = 0u64.to_le_bytes();
            let z32 = 0u32.to_le_bytes();
            pack_kernargs(
                &f_mmq.metadata,
                &[
                    &w_ptr.to_le_bytes(),
                    &0u64.to_le_bytes(),
                    &b_vy.to_le_bytes(),
                    &z64,
                    &z64,
                    &dst_ptr.to_le_bytes(),
                    &z64,
                    &z64,
                    &0u32.to_le_bytes(),
                    &0.0f32.to_le_bytes(),
                    &z64,
                    &z64,
                    &u3_kblk,
                    &3584u32.to_le_bytes(),
                    &128u32.to_le_bytes(),
                    &112u32.to_le_bytes(),
                    &128u32.to_le_bytes(),
                    &3584u32.to_le_bytes(),
                    &u3_one,
                    &u3_one,
                    &z32,
                    &z32,
                    &z32,
                    &u3_one,
                    &u3_one,
                    &z32,
                    &z32,
                    &z32,
                    &u3_one,
                    &u3_one,
                ],
            )
            .unwrap()
        };
        let swi_ka = pack_kernargs(
            &f_swi.metadata,
            &[
                &b_gate.to_le_bytes(),
                &b_up.to_le_bytes(),
                &b_glu.to_le_bytes(),
                &(3584u64 * 128).to_le_bytes(),
                &3584u64.to_le_bytes(),
                &3584u64.to_le_bytes(),
                &3584u64.to_le_bytes(),
            ],
        )
        .unwrap();
        let make_ft_ka = |dst_p: u64, meta_p: u64| {
            let mut u3_seqq = [0u8; 12];
            u3_seqq[8..12].copy_from_slice(&128u32.to_le_bytes());
            pack_kernargs(
                &f_ft.metadata,
                &[
                    &b_q.to_le_bytes(),
                    &b_k.to_le_bytes(),
                    &b_k.to_le_bytes(),
                    &0u64.to_le_bytes(),
                    &0u64.to_le_bytes(),
                    &0u64.to_le_bytes(),
                    &0u64.to_le_bytes(),
                    &dst_p.to_le_bytes(),
                    &meta_p.to_le_bytes(),
                    &0.125f32.to_le_bytes(),
                    &0.0f32.to_le_bytes(),
                    &0.0f32.to_le_bytes(),
                    &0u32.to_le_bytes(),
                    &0.0f32.to_le_bytes(),
                    &0.0f32.to_le_bytes(),
                    &64u32.to_le_bytes(),
                    &u3_seqq,
                    &16u32.to_le_bytes(),
                    &1u32.to_le_bytes(),
                    &64u32.to_le_bytes(),
                    &1024u32.to_le_bytes(),
                    &(1024u32 * 128).to_le_bytes(),
                    &64u32.to_le_bytes(),
                    &128u32.to_le_bytes(),
                    &4u32.to_le_bytes(),
                    &16u32.to_le_bytes(),
                    &64u32.to_le_bytes(),
                    &256u32.to_le_bytes(),
                    &(256u64 * 128).to_le_bytes(),
                    &64u32.to_le_bytes(),
                    &256u32.to_le_bytes(),
                    &(256u64 * 128).to_le_bytes(),
                    &0u32.to_le_bytes(),
                    &0u32.to_le_bytes(),
                    &0u32.to_le_bytes(),
                    &0u32.to_le_bytes(),
                    &0u64.to_le_bytes(),
                    &64u64.to_le_bytes(),
                    &(16u32 * 64).to_le_bytes(),
                ],
            )
            .unwrap()
        };
        let make_fc_ka = |real_dst: u64| {
            pack_kernargs(
                &f_fc.metadata,
                &[
                    &b_parts.to_le_bytes(),
                    &b_meta.to_le_bytes(),
                    &real_dst.to_le_bytes(),
                    &4u32.to_le_bytes(),
                ],
            )
            .unwrap()
        };

        // Combined test:
        // [qmmq0, mmq(Q), dup_qmmq1, mmq(K), fattn_tile(splitKV=4), fattn_combine, q_ffn, mmq(Gate), dup_qmmq2, mmq(Up), swiglu]
        // 11 input nodes -> collapses to:
        //   - dup_qmmq1 elided (1 fused_pair)
        //   - fattn_combine elided (1 fused_pair)
        //   - Gate + dup_qmmq2 + Up + swiglu -> GluT64x64 (3 fused_pairs)
        // Total = 5 fused_pairs, 6 steps!
        let build_prefill_graph = |fc_dst: u64| {
            let mut g = ExecutionGraph::new();
            let q0 = g.add_kernel_node(&f_qmmq, [128, 1, 1], [128, 1, 1], 0, make_qmmq_ka(), &[]).unwrap();
            let mq = g.add_kernel_node(&f_mmq, [64, 1, 1], [256, 1, 1], 0, make_mmq_ka(b_w_q, b_q), &[q0]).unwrap();
            let q1 = g.add_kernel_node(&f_qmmq, [128, 1, 1], [128, 1, 1], 0, make_qmmq_ka(), &[mq]).unwrap();
            let mk = g.add_kernel_node(&f_mmq, [64, 1, 1], [256, 1, 1], 0, make_mmq_ka(b_w_k, b_k), &[q1]).unwrap();
            let ft = g.add_kernel_node(&f_ft, [4, 4, 1], [128, 1, 1], 0, make_ft_ka(b_parts, b_meta), &[mk]).unwrap();
            let fc = g.add_kernel_node(&f_fc, [1, 16, 1], [64, 1, 1], 0, make_fc_ka(fc_dst), &[ft]).unwrap();
            let qf = g.add_kernel_node(&f_qmmq, [128, 1, 1], [128, 1, 1], 0, make_qmmq_ka(), &[fc]).unwrap();
            let mg = g.add_kernel_node(&f_mmq, [64, 1, 1], [256, 1, 1], 0, make_mmq_ka(b_w_g, b_gate), &[qf]).unwrap();
            let q2 = g.add_kernel_node(&f_qmmq, [128, 1, 1], [128, 1, 1], 0, make_qmmq_ka(), &[mg]).unwrap();
            let mu = g.add_kernel_node(&f_mmq, [64, 1, 1], [256, 1, 1], 0, make_mmq_ka(b_w_u, b_up), &[q2]).unwrap();
            g.add_kernel_node(&f_swi, [1024, 1, 1], [256, 1, 1], 0, swi_ka.clone(), &[mu]).unwrap();
            g
        };

        let g = build_prefill_graph(b_attn);
        let exec = ctx.instantiate_graph(&g).unwrap();
        assert_eq!(exec.fused_pairs(), 5, "dup_qmmq + fattn_combine + mmq_glu must elide 5 launches");
        // 6 kernel steps + 2 Split-K NativeMmqClear steps (Q & K have n_chunks=28 >= 16, base_ctas=112 < 228).
        assert_eq!(exec.step_count(), 8);

        ctx.launch_graph(&exec, None).unwrap();
        ctx.synchronize().unwrap();
        {
            let mut disp = rec.dispatched.lock().unwrap();
            assert_eq!(disp.len(), 4, "2 mock qmmq + 4 native dispatches");
            assert_eq!(disp[0].0, "amda_ggml_mmq_t64x64_q4_0");
            assert_eq!(disp[1].0, "amda_ggml_mmq_t64x64_q4_0");
            assert_eq!(disp[2].0, amda_compiler::GGML_FATTN_MFMA_F16);
            assert_eq!(disp[3].0, "amda_ggml_mmq_glu_t64x64_q4_0");
            assert_eq!(rec.mock_launches.load(Ordering::Relaxed), 2);
            disp.clear();
        }

        // Verify in-place exec_update works when fattn_combine dst updates cleanly
        let g2 = build_prefill_graph(b_attn2);
        assert!(ctx.try_update_graph_in_place(&exec, &g2).unwrap());

        // Verify Gate+Up+SwiGLU backs off cleanly when b_gate is read afterwards
        let mut g_live = build_prefill_graph(b_attn);
        let tail_ka = pack_kernargs(&f_rd.metadata, &[&b_gate.to_le_bytes()]).unwrap();
        g_live.add_kernel_node(&f_rd, [1, 1, 1], [64, 1, 1], 0, tail_ka, &[10]).unwrap();
        let exec_live = ctx.instantiate_graph(&g_live).unwrap();
        assert_eq!(exec_live.fused_pairs(), 3, "dup_qmmq(x2) + fattn_combine still elided when Gate stays live");
        // 9 kernel steps + 4 Split-K NativeMmqClear steps (Q, K, Gate, Up).
        assert_eq!(exec_live.step_count(), 13);

        drop(exec_live);
        drop(exec);
        for p in [
            b_norm, b_vy, b_w_q, b_w_k, b_w_g, b_w_u, b_q, b_k, b_gate, b_up, b_glu, b_parts,
            b_meta, b_attn, b_attn2,
        ] {
            ctx.free(p).unwrap();
        }
        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn m7_phase_b_prefill_binbcast_rmsnorm_fattn_and_aql_barrier_elision() {
        use amda_elf::{parse_hsaco, KernelMetadata};
        use amda_hal::{
            AqlPacketType, CodeObjectId, DeviceBackend, HalError, KernelDispatchPacket,
            KernelHandle, QueueId, SignalId,
        };
        use std::collections::HashMap;
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::Mutex;

        struct PhaseBBackend {
            inner: Arc<MockBackend>,
            next_id: AtomicU64,
            native_objs: Mutex<HashMap<u64, Vec<(u64, KernelMetadata)>>>,
            native_kernels: Mutex<HashMap<u64, KernelMetadata>>,
            mock_names: Mutex<HashMap<u64, String>>,
            submitted: Mutex<Vec<(String, bool)>>,
        }
        impl DeviceBackend for PhaseBBackend {
            fn devices(&self) -> &[amda_hal::DeviceInfo] { self.inner.devices() }
            fn alloc_vram(&self, d: usize, sz: usize, al: usize) -> Result<u64, HalError> { self.inner.alloc_vram(d, sz, al) }
            fn free_vram(&self, d: usize, ptr: u64) -> Result<(), HalError> { self.inner.free_vram(d, ptr) }
            fn register_userptr(&self, d: usize, p: *mut u8, sz: usize) -> Result<u64, HalError> { self.inner.register_userptr(d, p, sz) }
            fn unregister_userptr(&self, d: usize, gp: u64) -> Result<(), HalError> { self.inner.unregister_userptr(d, gp) }
            fn copy_htod(&self, d: usize, dst: u64, src: &[u8]) -> Result<(), HalError> { self.inner.copy_htod(d, dst, src) }
            fn copy_dtoh(&self, d: usize, dst: &mut [u8], src: u64) -> Result<(), HalError> { self.inner.copy_dtoh(d, dst, src) }
            fn copy_dtod(&self, d: usize, dst: u64, src: u64, len: usize) -> Result<(), HalError> { self.inner.copy_dtod(d, dst, src, len) }
            fn create_queue(&self, d: usize, sz: usize) -> Result<QueueId, HalError> { self.inner.create_queue(d, sz) }
            fn destroy_queue(&self, q: QueueId) -> Result<(), HalError> { self.inner.destroy_queue(q) }
            fn create_signal(&self, init: i64) -> Result<SignalId, HalError> { self.inner.create_signal(init) }
            fn destroy_signal(&self, s: SignalId) -> Result<(), HalError> { self.inner.destroy_signal(s) }
            fn signal_load(&self, s: SignalId) -> Result<i64, HalError> { self.inner.signal_load(s) }
            fn signal_store(&self, s: SignalId, v: i64) -> Result<(), HalError> { self.inner.signal_store(s, v) }
            fn signal_wait(&self, s: SignalId, exp: i64) -> Result<(), HalError> { self.inner.signal_wait(s, exp) }
            fn load_code_object(&self, d: usize, hsaco: &[u8]) -> Result<CodeObjectId, HalError> {
                let parsed = parse_hsaco(hsaco).map_err(|e| HalError::InvalidCodeObject(e.to_string()))?;
                if parsed.amda_ir_payload.is_some() {
                    return self.inner.load_code_object(d, hsaco);
                }
                let oid = self.next_id.fetch_add(1, Ordering::Relaxed);
                let mut list = Vec::with_capacity(parsed.kernels.len());
                let mut nk = self.native_kernels.lock().unwrap();
                for km in parsed.kernels {
                    let kid = self.next_id.fetch_add(1, Ordering::Relaxed);
                    nk.insert(kid, km.clone());
                    list.push((kid, km));
                }
                self.native_objs.lock().unwrap().insert(oid, list);
                Ok(CodeObjectId(oid))
            }
            fn unload_code_object(&self, obj: CodeObjectId) -> Result<(), HalError> {
                if let Some(list) = self.native_objs.lock().unwrap().remove(&obj.0) {
                    let mut nk = self.native_kernels.lock().unwrap();
                    for (kid, _) in list { nk.remove(&kid); }
                    return Ok(());
                }
                self.inner.unload_code_object(obj)
            }
            fn get_kernel(&self, obj: CodeObjectId, name: &str) -> Result<(KernelHandle, KernelMetadata), HalError> {
                if let Some(list) = self.native_objs.lock().unwrap().get(&obj.0) {
                    for (kid, km) in list {
                        if km.name == name { return Ok((KernelHandle(*kid), km.clone())); }
                    }
                    return Err(HalError::KernelNotFound(name.to_owned()));
                }
                let (h, km) = self.inner.get_kernel(obj, name)?;
                self.mock_names.lock().unwrap().insert(h.0, km.name.clone());
                Ok((h, km))
            }
            fn submit_aql_packet(&self, q: QueueId, pkt_bytes: &[u8; 64]) -> Result<(), HalError> {
                let (pt, barrier, _, _) =
                    amda_hal::decode_aql_header(u16::from_le_bytes([pkt_bytes[0], pkt_bytes[1]]));
                if pt == AqlPacketType::KernelDispatch as u8 {
                    let pkt = KernelDispatchPacket::from_bytes(pkt_bytes);
                    let name = self
                        .native_kernels
                        .lock()
                        .unwrap()
                        .get(&pkt.kernel_object)
                        .map(|m| m.name.clone())
                        .or_else(|| self.mock_names.lock().unwrap().get(&pkt.kernel_object).cloned())
                        .unwrap_or_else(|| "mock".to_string());
                    self.submitted.lock().unwrap().push((name, barrier));
                    if pkt.completion_signal != 0 {
                        self.signal_store(SignalId(pkt.completion_signal), 0)?;
                        return Ok(());
                    }
                    if self.native_kernels.lock().unwrap().contains_key(&pkt.kernel_object) {
                        return Ok(());
                    }
                }
                self.inner.submit_aql_packet(q, pkt_bytes)
            }
        }

        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx942));
        let rec = Arc::new(PhaseBBackend {
            inner: mock,
            next_id: AtomicU64::new(0xC000_0000),
            native_objs: Mutex::new(HashMap::new()),
            native_kernels: Mutex::new(HashMap::new()),
            mock_names: Mutex::new(HashMap::new()),
            submitted: Mutex::new(Vec::new()),
        });
        let rt = Runtime::with_backend(Arc::clone(&rec) as Arc<dyn DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();
        ctx.set_force_mmq_fastpath(true);

        let qmmq_sym = "_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvlllllji";
        let mmq_sym = "_Z9mul_mat_qIL9ggml_type2ELi64ELb0EL9ggml_prec0ELb0ELb0EL14mmq_iter_order0EEvPKcS3_PKiS6_PK25ggml_cuda_mm_id_tile_specPfSB_PKf11ggml_glu_opfff";
        let bcast_sym = "_Z11k_bin_bcastIXadL_ZN42_INTERNAL_ecdb276d_11_binbcast_cu_6840010b6op_addEffEEfffJPKfEEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3_";
        let rms_sym = "_Z12rms_norm_f32IfLi1024ELi4ELb1ELb1ELb0ELb0EfEvPKT_PS1_iiilllfPKflll5uint3S7_S7_S7_PKT0_lllS7_S7_S7_S7_f";
        let swiglu_sym = "_Z21unary_gated_op_kernelIL_ZL7op_silufEfEvPKT_S2_PS0_llll";
        let ft_sym = "_Z15flash_attn_tileILi64ELi64ELi32ELi1ELb0ELb0EL9ggml_type1ELS0_1ELb0ELb0EEvPKfPKvS3_S3_S3_PKiS5_PfP6float2fffifffi5uint3iiiiiiiiiiiiiliiiliiill";

        let ptx = format!(
            ".version 8.0\n.target sm_80\n.address_size 64\n\
             .visible .entry {qmmq_sym}(\n\
               .param .u64 q0, .param .u64 q1, .param .u64 q2, .param .u64 q3,\n\
               .param .u64 q4, .param .u64 q5, .param .u64 q6, .param .u64 q7,\n\
               .param .u32 q8, .param .u32 q9\n\
             ) {{ ret; }}\n\
             .visible .entry {mmq_sym}(\n\
               .param .u64 p0, .param .u64 p1, .param .u64 p2, .param .u64 p3, .param .u64 p4,\n\
               .param .u64 p5, .param .u64 p6, .param .u64 p7, .param .u32 p8, .param .f32 p9,\n\
               .param .u64 p10, .param .u64 p11,\n\
               .param .align 4 .b8 p12[12], .param .s32 p13, .param .s32 p14, .param .s32 p15, .param .s32 p16, .param .s32 p17,\n\
               .param .align 4 .b8 p18[12], .param .align 4 .b8 p19[12], .param .s32 p20, .param .s32 p21, .param .s32 p22,\n\
               .param .align 4 .b8 p23[12], .param .align 4 .b8 p24[12], .param .s32 p25, .param .s32 p26, .param .s32 p27,\n\
               .param .align 4 .b8 p28[12], .param .align 4 .b8 p29[12]\n\
             ) {{ ret; }}\n\
             .visible .entry {bcast_sym}(\n\
               .param .u64 b0, .param .u64 b1, .param .u64 b2,\n\
               .param .u32 b3, .param .u32 b4, .param .u32 b5,\n\
               .param .align 4 .b8 b6[12], .param .align 4 .b8 b7[12], .param .align 4 .b8 b8[12],\n\
               .param .align 4 .b8 b9[12], .param .align 4 .b8 b10[12],\n\
               .param .u32 b11, .param .u32 b12, .param .u32 b13, .param .u32 b14, .param .u32 b15,\n\
               .param .u32 b16, .param .u32 b17, .param .u32 b18, .param .u32 b19, .param .u32 b20, .param .u32 b21,\n\
               .param .u64 b22\n\
             ) {{ ret; }}\n\
             .visible .entry {rms_sym}(\n\
               .param .u64 r0, .param .u64 r1, .param .u32 r2, .param .u32 r3, .param .u32 r4,\n\
               .param .u64 r5, .param .u64 r6, .param .u64 r7, .param .f32 r8, .param .u64 r9,\n\
               .param .u64 r10, .param .u64 r11, .param .u64 r12,\n\
               .param .align 4 .b8 r13[12], .param .align 4 .b8 r14[12], .param .align 4 .b8 r15[12], .param .align 4 .b8 r16[12],\n\
               .param .u64 r17, .param .u64 r18, .param .u64 r19, .param .u64 r20,\n\
               .param .align 4 .b8 r21[12], .param .align 4 .b8 r22[12], .param .align 4 .b8 r23[12], .param .align 4 .b8 r24[12],\n\
               .param .f32 r25\n\
             ) {{ ret; }}\n\
             .visible .entry {swiglu_sym}(\n\
               .param .u64 s0, .param .u64 s1, .param .u64 s2,\n\
               .param .u64 s3, .param .u64 s4, .param .u64 s5, .param .u64 s6\n\
             ) {{ ret; }}\n\
             .visible .entry {ft_sym}(\n\
               .param .u64 a0, .param .u64 a1, .param .u64 a2, .param .u64 a3, .param .u64 a4,\n\
               .param .u64 a5, .param .u64 a6, .param .u64 a7, .param .u64 a8,\n\
               .param .f32 a9, .param .f32 a10, .param .f32 a11, .param .u32 a12,\n\
               .param .f32 a13, .param .f32 a14, .param .u32 a15, .param .align 4 .b8 a16[12],\n\
               .param .u32 a17, .param .u32 a18, .param .u32 a19, .param .u32 a20, .param .u32 a21,\n\
               .param .u32 a22, .param .u32 a23, .param .u32 a24, .param .u32 a25, .param .u32 a26,\n\
               .param .u32 a27, .param .u64 a28, .param .u32 a29, .param .u32 a30, .param .u64 a31,\n\
               .param .u32 a32, .param .u32 a33, .param .u32 a34, .param .u32 a35, .param .u64 a36,\n\
               .param .u64 a37, .param .u32 a38\n\
             ) {{ ret; }}\n"
        );
        let module = ctx.load_module(ptx.as_bytes()).unwrap();
        let f_qmmq = module.get_function(qmmq_sym).unwrap();
        let f_mmq = module.get_function(mmq_sym).unwrap();
        let f_bcast = module.get_function(bcast_sym).unwrap();
        let f_rms = module.get_function(rms_sym).unwrap();
        let f_swi = module.get_function(swiglu_sym).unwrap();
        let f_ft = module.get_function(ft_sym).unwrap();

        let b_norm = ctx.alloc(3584 * 128 * 4).unwrap();
        let b_vy = ctx.alloc(112 * 128 * 144).unwrap();
        let b_w_q = ctx.alloc(4096 * 128 * 18).unwrap();
        let b_w_k = ctx.alloc(4096 * 128 * 18).unwrap();
        let b_w_g = ctx.alloc(4096 * 128 * 18).unwrap();
        let b_w_u = ctx.alloc(4096 * 128 * 18).unwrap();
        let b_bias = ctx.alloc(3584 * 4).unwrap();
        let b_rms_w = ctx.alloc(3584 * 4).unwrap();
        // Gate/Up temps share scratch pool overwritten by Layer L+1 rms_norm + bcast + fattn_tile
        let b_gate = ctx.alloc(3584 * 128 * 4).unwrap();
        let b_up = ctx.alloc(3584 * 128 * 4).unwrap();
        let b_q = ctx.alloc(3584 * 128 * 4).unwrap();
        let b_k = ctx.alloc(3584 * 128 * 4).unwrap();
        let b_glu = ctx.alloc(3584 * 128 * 4).unwrap();
        let b_x_next = ctx.alloc(3584 * 128 * 4).unwrap();
        let b_meta = ctx.alloc(128 * 16 * 8).unwrap();

        let u3 = |v: u32| {
            let mut b = [0u8; 12];
            b[8..12].copy_from_slice(&v.to_le_bytes());
            b
        };
        let u3_one = u3(1);
        let u3_kblk = u3(112);
        let z64 = 0u64.to_le_bytes();
        let z32 = 0u32.to_le_bytes();

        let make_qmmq_ka = || {
            pack_kernargs(
                &f_qmmq.metadata,
                &[
                    &b_norm.to_le_bytes(),
                    &0u64.to_le_bytes(),
                    &b_vy.to_le_bytes(),
                    &3584u64.to_le_bytes(),
                    &3584u64.to_le_bytes(),
                    &(3584u64 * 128).to_le_bytes(),
                    &0u64.to_le_bytes(),
                    &3584u64.to_le_bytes(),
                    &128u32.to_le_bytes(),
                    &1u32.to_le_bytes(),
                ],
            )
            .unwrap()
        };
        let make_mmq_ka = |w_ptr: u64, dst_ptr: u64| {
            pack_kernargs(
                &f_mmq.metadata,
                &[
                    &w_ptr.to_le_bytes(),
                    &0u64.to_le_bytes(),
                    &b_vy.to_le_bytes(),
                    &z64,
                    &z64,
                    &dst_ptr.to_le_bytes(),
                    &z64,
                    &z64,
                    &0u32.to_le_bytes(),
                    &0.0f32.to_le_bytes(),
                    &z64,
                    &z64,
                    &u3_kblk,
                    &3584u32.to_le_bytes(),
                    &128u32.to_le_bytes(),
                    &112u32.to_le_bytes(),
                    &128u32.to_le_bytes(),
                    &3584u32.to_le_bytes(),
                    &u3_one,
                    &u3_one,
                    &z32,
                    &z32,
                    &z32,
                    &u3_one,
                    &u3_one,
                    &z32,
                    &z32,
                    &z32,
                    &u3_one,
                    &u3_one,
                ],
            )
            .unwrap()
        };
        let make_bcast_ka = |src0: u64, dst: u64, ne0: u32, ne1: u32| {
            pack_kernargs(
                &f_bcast.metadata,
                &[
                    &src0.to_le_bytes(),
                    &b_bias.to_le_bytes(),
                    &dst.to_le_bytes(),
                    &ne0.to_le_bytes(),
                    &ne1.to_le_bytes(),
                    &1u32.to_le_bytes(),
                    &u3_one,
                    &u3(ne0),
                    &u3_one,
                    &u3_one,
                    &u3_one,
                    &ne0.to_le_bytes(),
                    &(ne0 * ne1).to_le_bytes(),
                    &(ne0 * ne1).to_le_bytes(),
                    &1u32.to_le_bytes(),
                    &ne0.to_le_bytes(),
                    &(ne0 * ne1).to_le_bytes(),
                    &(ne0 * ne1).to_le_bytes(),
                    &1u32.to_le_bytes(),
                    &z32,
                    &z32,
                    &z32,
                    &z64,
                ],
            )
            .unwrap()
        };
        let rms_ka = pack_kernargs(
            &f_rms.metadata,
            &[
                &b_x_next.to_le_bytes(),
                &b_gate.to_le_bytes(),
                &3584u32.to_le_bytes(),
                &1u32.to_le_bytes(),
                &1u32.to_le_bytes(),
                &3584u64.to_le_bytes(),
                &z64,
                &z64,
                &1e-6f32.to_le_bytes(),
                &b_rms_w.to_le_bytes(),
                &z64,
                &z64,
                &z64,
                &u3(3584),
                &u3_one,
                &u3_one,
                &u3_one,
                &z64,
                &z64,
                &z64,
                &z64,
                &u3_one,
                &u3_one,
                &u3_one,
                &u3_one,
                &1.0f32.to_le_bytes(),
            ],
        )
        .unwrap();
        let ft_ka = pack_kernargs(
            &f_ft.metadata,
            &[
                &b_q.to_le_bytes(),
                &b_k.to_le_bytes(),
                &b_k.to_le_bytes(),
                &z64,
                &z64,
                &z64,
                &z64,
                &b_up.to_le_bytes(),
                &b_meta.to_le_bytes(),
                &0.125f32.to_le_bytes(),
                &0.0f32.to_le_bytes(),
                &0.0f32.to_le_bytes(),
                &1u32.to_le_bytes(),
                &0.0f32.to_le_bytes(),
                &0.0f32.to_le_bytes(),
                &128u32.to_le_bytes(),
                &u3(128),
                &28u32.to_le_bytes(),
                &1u32.to_le_bytes(),
                &z32,
                &z32,
                &z32,
                &z32,
                &z32,
                &z32,
                &z32,
                &z32,
                &128u32.to_le_bytes(),
                &z64,
                &z32,
                &z32,
                &z64,
                &z32,
                &z32,
                &z32,
                &z32,
                &z64,
                &z64,
                &1u32.to_le_bytes(),
            ],
        )
        .unwrap();
        let swi_ka = pack_kernargs(
            &f_swi.metadata,
            &[
                &b_gate.to_le_bytes(),
                &b_up.to_le_bytes(),
                &b_glu.to_le_bytes(),
                &(3584u64 * 128).to_le_bytes(),
                &3584u64.to_le_bytes(),
                &3584u64.to_le_bytes(),
                &3584u64.to_le_bytes(),
            ],
        )
        .unwrap();

        let mut g = ExecutionGraph::new();
        // Match real KFD hardware where `NativeMmqClear` lowers to an AQL `memset_d32` packet
        // so `wavefront_schedule_aql_batch` keeps `Q || K` and `bcast(Q) || bcast(K)` grouped.
        g.set_force_gpu_memops(true);
        let q0 = g.add_kernel_node(&f_qmmq, [128, 1, 1], [128, 1, 1], 0, make_qmmq_ka(), &[]).unwrap();
        let mq = g.add_kernel_node(&f_mmq, [64, 1, 1], [256, 1, 1], 0, make_mmq_ka(b_w_q, b_q), &[q0]).unwrap();
        let bq = g.add_kernel_node(&f_bcast, [14, 128, 1], [256, 1, 1], 0, make_bcast_ka(b_q, b_q, 3584, 128), &[mq]).unwrap();
        // K quantization after bcast(Q) must elide cleanly and run without inter-barrier against K vs Q
        let q1 = g.add_kernel_node(&f_qmmq, [128, 1, 1], [128, 1, 1], 0, make_qmmq_ka(), &[bq]).unwrap();
        let mk = g.add_kernel_node(&f_mmq, [64, 1, 1], [256, 1, 1], 0, make_mmq_ka(b_w_k, b_k), &[q1]).unwrap();
        let bk = g.add_kernel_node(&f_bcast, [14, 128, 1], [256, 1, 1], 0, make_bcast_ka(b_k, b_k, 3584, 128), &[mk]).unwrap();
        // Glu(Gate+Up+SwiGLU) followed by next-layer multi-row rms_norm -> Gate & fattn_tile(ne01_z=128) -> Up
        let qf = g.add_kernel_node(&f_qmmq, [128, 1, 1], [128, 1, 1], 0, make_qmmq_ka(), &[bk]).unwrap();
        let mg = g.add_kernel_node(&f_mmq, [64, 1, 1], [256, 1, 1], 0, make_mmq_ka(b_w_g, b_gate), &[qf]).unwrap();
        let q2 = g.add_kernel_node(&f_qmmq, [128, 1, 1], [128, 1, 1], 0, make_qmmq_ka(), &[mg]).unwrap();
        let mu = g.add_kernel_node(&f_mmq, [64, 1, 1], [256, 1, 1], 0, make_mmq_ka(b_w_u, b_up), &[q2]).unwrap();
        let swi = g.add_kernel_node(&f_swi, [1024, 1, 1], [256, 1, 1], 0, swi_ka, &[mu]).unwrap();
        let rms = g.add_kernel_node(&f_rms, [128, 1, 1], [1024, 1, 1], 0, rms_ka, &[swi]).unwrap();
        g.add_kernel_node(&f_ft, [4, 28, 1], [128, 1, 1], 0, ft_ka, &[rms]).unwrap();

        let exec = ctx.instantiate_graph(&g).unwrap();
        // Elisions expected: q1 (across bq), qf (across bk!), + q2 + Up + swi inside GluT64x64 => 5 fused_pairs
        assert_eq!(exec.fused_pairs(), 5, "bcast must allow dup_qmmq elision across Q/K/FFN and multi-row rms_norm + fattn_tile must unlock GluT64x64");
        ctx.launch_graph(&exec, None).unwrap();
        ctx.synchronize().unwrap();

        {
            let sub = rec.submitted.lock().unwrap();
            let mmq_pos: Vec<(usize, bool)> = sub
                .iter()
                .enumerate()
                .filter(|(_, (n, _))| n == "amda_ggml_mmq_t64x64_q4_0")
                .map(|(idx, (_, b))| (idx, *b))
                .collect();
            assert_eq!(mmq_pos.len(), 2, "two MMQ dispatches (Q and K)");
            // Wavefront scheduler groups Q and K at level 1 before bcast(Q)/bcast(K) at level 2.
            assert_eq!(mmq_pos[0].0 + 1, mmq_pos[1].0, "Q and K MMQ dispatches must be grouped adjacently");
            assert!(!mmq_pos[1].1, "independent K MMQ after Q must have barrier = false");

            let bcast_pos: Vec<(usize, bool)> = sub
                .iter()
                .enumerate()
                .filter(|(_, (n, _))| n == bcast_sym)
                .map(|(idx, (_, b))| (idx, *b))
                .collect();
            assert_eq!(bcast_pos.len(), 2, "two bcast dispatches (Q and K)");
            assert_eq!(bcast_pos[0].0 + 1, bcast_pos[1].0, "bcast(Q) and bcast(K) must be grouped in level 2");
            assert!(bcast_pos[0].0 > mmq_pos[1].0, "level-2 bcasts must follow level-1 MMQs");
            assert!(!bcast_pos[1].1, "independent bcast(K) must have barrier = false");
        }

        drop(exec);
        for p in [
            b_norm, b_vy, b_w_q, b_w_k, b_w_g, b_w_u, b_bias, b_rms_w, b_gate, b_up, b_q, b_k,
            b_glu, b_x_next, b_meta,
        ] {
            ctx.free(p).unwrap();
        }
        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn native_q4_0_graph_nodes_unlock_concurrent_wavefront_scheduling() {
        use amda_elf::KernelMetadata;
        use amda_hal::{
            AqlPacketType, CodeObjectId, DeviceBackend, DeviceInfo, HalError,
            KernelDispatchPacket, KernelHandle, QueueId, SignalId,
        };
        use std::sync::{Arc, Mutex};

        struct Q4SchedBackend {
            inner: MockBackend,
            submitted: Mutex<Vec<bool>>,
        }

        impl DeviceBackend for Q4SchedBackend {
            fn devices(&self) -> &[DeviceInfo] { self.inner.devices() }
            fn alloc_vram(&self, d: usize, s: usize, a: usize) -> Result<u64, HalError> { self.inner.alloc_vram(d, s, a) }
            fn free_vram(&self, d: usize, p: u64) -> Result<(), HalError> { self.inner.free_vram(d, p) }
            fn copy_htod(&self, d: usize, dst: u64, src: &[u8]) -> Result<(), HalError> { self.inner.copy_htod(d, dst, src) }
            fn copy_dtoh(&self, d: usize, dst: &mut [u8], src: u64) -> Result<(), HalError> { self.inner.copy_dtoh(d, dst, src) }
            fn copy_dtod(&self, d: usize, dst: u64, src: u64, len: usize) -> Result<(), HalError> { self.inner.copy_dtod(d, dst, src, len) }
            fn load_code_object(&self, d: usize, hsaco: &[u8]) -> Result<CodeObjectId, HalError> { self.inner.load_code_object(d, hsaco) }
            fn unload_code_object(&self, o: CodeObjectId) -> Result<(), HalError> { self.inner.unload_code_object(o) }
            fn get_kernel(&self, o: CodeObjectId, n: &str) -> Result<(KernelHandle, KernelMetadata), HalError> { self.inner.get_kernel(o, n) }
            fn create_queue(&self, d: usize, s: usize) -> Result<QueueId, HalError> { self.inner.create_queue(d, s) }
            fn destroy_queue(&self, q: QueueId) -> Result<(), HalError> { self.inner.destroy_queue(q) }
            fn create_signal(&self, iv: i64) -> Result<SignalId, HalError> { self.inner.create_signal(iv) }
            fn destroy_signal(&self, s: SignalId) -> Result<(), HalError> { self.inner.destroy_signal(s) }
            fn signal_load(&self, s: SignalId) -> Result<i64, HalError> { self.inner.signal_load(s) }
            fn signal_store(&self, s: SignalId, v: i64) -> Result<(), HalError> { self.inner.signal_store(s, v) }
            fn signal_wait(&self, s: SignalId, exp: i64) -> Result<(), HalError> { self.inner.signal_wait(s, exp) }
            fn submit_aql_packet(&self, q: QueueId, pkt: &[u8; 64]) -> Result<(), HalError> {
                let (pt, barrier, _, _) =
                    amda_hal::decode_aql_header(u16::from_le_bytes([pkt[0], pkt[1]]));
                if pt == AqlPacketType::KernelDispatch as u8 {
                    let dp = KernelDispatchPacket::from_bytes(pkt);
                    self.submitted.lock().unwrap().push(barrier);
                    if dp.completion_signal != 0 {
                        self.signal_store(SignalId(dp.completion_signal), 0)?;
                        return Ok(());
                    }
                }
                self.inner.submit_aql_packet(q, pkt)
            }
        }

        let rec = Arc::new(Q4SchedBackend {
            inner: MockBackend::with_isa(IsaTarget::Gfx942),
            submitted: Mutex::new(Vec::new()),
        });
        let rt = Runtime::with_backend(rec.clone());
        let ctx = rt.create_context(0).unwrap();

        let ptx = ".version 7.8\n.target sm_80\n.address_size 64\n\
            .visible .entry amda_q4_0_tile128_mfma_gemm(\
              .param .u64 p0, .param .u64 p1, .param .u64 p2,\
              .param .u32 p3, .param .u32 p4, .param .u32 p5, .param .u32 p6, .param .u32 p7,\
              .param .f32 p8, .param .f32 p9, .param .u32 p10, .param .u32 p11, .param .u32 p12,\
              .param .u64 p13, .param .u64 p14\
            ) { ret; }\n";
        let mod_128 = ctx.load_module(ptx.as_bytes()).unwrap();
        let f_128 = mod_128.get_function("amda_q4_0_tile128_mfma_gemm").unwrap();

        let b_in = ctx.alloc(512 * 896 * 2).unwrap();
        let w1 = ctx.alloc(4864 * 896).unwrap();
        let w2 = ctx.alloc(4864 * 896).unwrap();
        let c1 = ctx.alloc(4864 * 512 * 2).unwrap();
        let c2 = ctx.alloc(4864 * 512 * 2).unwrap();
        let ws = ctx.alloc(48 * 1024 * 1024).unwrap();

        let make_q4_ka = |w: u64, c: u64, sk: u32| {
            let mut ka = vec![0u8; 80];
            ka[0..8].copy_from_slice(&w.to_le_bytes());
            ka[8..16].copy_from_slice(&b_in.to_le_bytes());
            ka[16..24].copy_from_slice(&c.to_le_bytes());
            ka[24..28].copy_from_slice(&4864u32.to_le_bytes());
            ka[28..32].copy_from_slice(&512u32.to_le_bytes());
            ka[32..36].copy_from_slice(&896u32.to_le_bytes());
            ka[36..40].copy_from_slice(&896u32.to_le_bytes());
            ka[40..44].copy_from_slice(&4864u32.to_le_bytes());
            ka[60..64].copy_from_slice(&sk.to_le_bytes());
            ka[64..72].copy_from_slice(&ws.to_le_bytes());
            ka
        };

        let mut g_par = ExecutionGraph::new();
        g_par.add_kernel_node(&f_128, [38, 4, 1], [256, 1, 1], 0, make_q4_ka(w1, c1, 1), &[]).unwrap();
        g_par.add_kernel_node(&f_128, [38, 4, 1], [256, 1, 1], 0, make_q4_ka(w2, c2, 1), &[]).unwrap();
        let exec_par = ctx.instantiate_graph_with_fusion(&g_par, false).unwrap();
        ctx.launch_graph(&exec_par, None).unwrap();
        ctx.synchronize().unwrap();
        {
            let mut sub = rec.submitted.lock().unwrap();
            assert_eq!(sub.len(), 2);
            assert!(sub[0], "first Q4 dispatch starts wave");
            assert!(!sub[1], "second independent Q4 dispatch sharing B_ptr must run concurrently (barrier=false)");
            sub.clear();
        }

        let mut g_sk = ExecutionGraph::new();
        g_sk.add_kernel_node(&f_128, [38, 4, 4], [256, 1, 1], 0, make_q4_ka(w1, c1, 4), &[]).unwrap();
        g_sk.add_kernel_node(&f_128, [38, 4, 4], [256, 1, 1], 0, make_q4_ka(w2, c2, 4), &[]).unwrap();
        let exec_sk = ctx.instantiate_graph_with_fusion(&g_sk, false).unwrap();
        ctx.launch_graph(&exec_sk, None).unwrap();
        ctx.synchronize().unwrap();
        {
            let sub = rec.submitted.lock().unwrap();
            assert_eq!(sub.len(), 2);
            assert!(sub[1], "Split-K Q4 dispatches sharing ws_partial must keep barrier=true");
        }

        drop(exec_sk);
        drop(exec_par);
        for p in [b_in, w1, w2, c1, c2, ws] {
            ctx.free(p).unwrap();
        }
        ctx.unload_module(mod_128).unwrap();
    }

    mod fence_capture {
        use super::*;
        use amda_elf::KernelMetadata;
        use amda_hal::{
            AqlPacketType, CodeObjectId, DeviceBackend, DeviceInfo, FenceScope, HalError,
            KernelDispatchPacket, KernelHandle, QueueId, SignalId,
        };
        use std::sync::{Arc, Mutex};

        pub(super) struct FenceCaptureBackend {
            inner: MockBackend,
            pub(super) headers: Mutex<Vec<(bool, FenceScope, FenceScope)>>,
            native_objs: Mutex<std::collections::HashMap<u64, Vec<KernelMetadata>>>,
        }

        impl DeviceBackend for FenceCaptureBackend {
            fn devices(&self) -> &[DeviceInfo] { self.inner.devices() }
            fn alloc_vram(&self, d: usize, s: usize, a: usize) -> Result<u64, HalError> { self.inner.alloc_vram(d, s, a) }
            fn free_vram(&self, d: usize, p: u64) -> Result<(), HalError> { self.inner.free_vram(d, p) }
            fn copy_htod(&self, d: usize, dst: u64, src: &[u8]) -> Result<(), HalError> { self.inner.copy_htod(d, dst, src) }
            fn copy_dtoh(&self, d: usize, dst: &mut [u8], src: u64) -> Result<(), HalError> { self.inner.copy_dtoh(d, dst, src) }
            fn copy_dtod(&self, d: usize, dst: u64, src: u64, len: usize) -> Result<(), HalError> { self.inner.copy_dtod(d, dst, src, len) }
            fn load_code_object(&self, d: usize, hsaco: &[u8]) -> Result<CodeObjectId, HalError> {
                match self.inner.load_code_object(d, hsaco) {
                    Ok(id) => Ok(id),
                    Err(_) => {
                        let img = amda_elf::parse_hsaco(hsaco).map_err(|e| {
                            HalError::InvalidCodeObject(format!("HSACO parse error: {e}"))
                        })?;
                        let mut objs = self.native_objs.lock().unwrap();
                        let id = 0x8000_0000u64 + objs.len() as u64;
                        objs.insert(id, img.kernels);
                        Ok(CodeObjectId(id))
                    }
                }
            }
            fn unload_code_object(&self, o: CodeObjectId) -> Result<(), HalError> {
                if o.0 >= 0x8000_0000u64 {
                    self.native_objs.lock().unwrap().remove(&o.0);
                    return Ok(());
                }
                self.inner.unload_code_object(o)
            }
            fn get_kernel(&self, o: CodeObjectId, n: &str) -> Result<(KernelHandle, KernelMetadata), HalError> {
                if o.0 >= 0x8000_0000u64 {
                    let objs = self.native_objs.lock().unwrap();
                    if let Some(ks) = objs.get(&o.0) {
                        if let Some((idx, km)) = ks.iter().enumerate().find(|(_, k)| k.name == n) {
                            return Ok((KernelHandle(0x9000_0000u64 + idx as u64), km.clone()));
                        }
                    }
                    return Err(HalError::InvalidHandle("native kernel"));
                }
                self.inner.get_kernel(o, n)
            }
            fn create_queue(&self, d: usize, s: usize) -> Result<QueueId, HalError> { self.inner.create_queue(d, s) }
            fn destroy_queue(&self, q: QueueId) -> Result<(), HalError> { self.inner.destroy_queue(q) }
            fn create_signal(&self, iv: i64) -> Result<SignalId, HalError> { self.inner.create_signal(iv) }
            fn destroy_signal(&self, s: SignalId) -> Result<(), HalError> { self.inner.destroy_signal(s) }
            fn signal_load(&self, s: SignalId) -> Result<i64, HalError> { self.inner.signal_load(s) }
            fn signal_store(&self, s: SignalId, v: i64) -> Result<(), HalError> { self.inner.signal_store(s, v) }
            fn signal_wait(&self, s: SignalId, exp: i64) -> Result<(), HalError> { self.inner.signal_wait(s, exp) }
            fn submit_aql_packet(&self, q: QueueId, pkt: &[u8; 64]) -> Result<(), HalError> {
                let (pt, barrier, acq, rel) =
                    amda_hal::decode_aql_header(u16::from_le_bytes([pkt[0], pkt[1]]));
                if pt == AqlPacketType::KernelDispatch as u8 {
                    self.headers.lock().unwrap().push((barrier, acq, rel));
                    let dp = KernelDispatchPacket::from_bytes(pkt);
                    if dp.kernel_object >= 0x9000_0000u64 {
                        if dp.completion_signal != 0 {
                            self.signal_store(SignalId(dp.completion_signal), 0)?;
                        }
                        return Ok(());
                    }
                    if dp.completion_signal != 0 {
                        self.signal_store(SignalId(dp.completion_signal), 0)?;
                        return Ok(());
                    }
                }
                self.inner.submit_aql_packet(q, pkt)
            }
        }

        pub(super) fn recorder() -> Arc<FenceCaptureBackend> {
            Arc::new(FenceCaptureBackend {
                inner: MockBackend::with_isa(IsaTarget::Gfx942),
                headers: Mutex::new(Vec::new()),
                native_objs: Mutex::new(std::collections::HashMap::new()),
            })
        }

        #[test]
        fn htod_then_event_requires_system_acquire() {
            let rec = recorder();
            let rt = Runtime::with_backend(rec.clone());
            let ctx = rt.create_context(0).unwrap();
            ctx.set_sync_launch(false);
            let module = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
            let add = module.get_function("vector_add").unwrap();
            let src = ctx.alloc(1028).unwrap();
            let dst = ctx.alloc(1028).unwrap();
            let event = ctx.create_event(0).unwrap();
            let launch = || {
                let input = src.to_le_bytes();
                let args: &[&[u8]] = &[&input, &input, &dst.to_le_bytes(), &1u32.to_le_bytes()];
                ctx.launch_kernel(&add, [1; 3], [64, 1, 1], 0, None, args).unwrap();
            };
            // Consume any pending module-load acquire before reusing src.
            ctx.copy_htod(src, &[7; 1028]).unwrap();
            launch();
            ctx.copy_htod_on_stream(src, &[1; 1028], None).unwrap();
            ctx.record_event(&event, None).unwrap();
            launch();
            ctx.synchronize().unwrap();
            assert_eq!(rec.headers.lock().unwrap()[1].1, FenceScope::System);
            ctx.destroy_event(event).unwrap();
            ctx.free(src).unwrap();
            ctx.free(dst).unwrap();
            ctx.unload_module(module).unwrap();
        }
    }

    #[test]
    fn tp_collective_fusion_4node_3node_and_system_fence() {
        use amda_hal::FenceScope;
        let rec = fence_capture::recorder();
        let rt = Runtime::with_backend(rec.clone());
        let ctx = rt.create_context(0).unwrap();

        let sym_params: String = (0..8)
            .map(|i| format!(".param .u64 s{i}, "))
            .chain((0..8).map(|i| format!(".param .u64 c{i}, ")))
            .collect();
        let ptx = format!(
            ".version 7.8\n.target sm_80\n.address_size 64\n\
             .visible .entry amda_tile_gemv_tn_f16(\
               .param .u64 p0, .param .u64 p1, .param .u64 p2,\
               .param .u32 p3, .param .u32 p4, .param .u32 p5, .param .u32 p6, .param .u32 p7, .param .u32 p8,\
               .param .u64 p9, .param .u64 p10, .param .u64 p11,\
               .param .u32 p12, .param .u32 p13, .param .f32 p14, .param .f32 p15, .param .u32 p16\
             ) {{ ret; }}\n\
             .visible .entry amda_nccl_xgmi_oneshot_f16(\
               .param .u64 sptr, .param .u64 rptr, {sym_params}\
               .param .u32 rk, .param .u32 nr, .param .u64 nv, .param .u32 opf, .param .u64 ss\
             ) {{ ret; }}\n\
             .visible .entry amda_tp_residual_add_f16(\
               .param .u64 ho, .param .u64 ari, .param .u64 ri, .param .u64 cnt\
             ) {{ ret; }}\n\
             .visible .entry amda_tp_rmsnorm_f16(\
               .param .u64 no, .param .u64 hi, .param .u64 w, .param .u64 cnt, .param .f32 eps\
             ) {{ ret; }}\n\
             .visible .entry post_consumer(.param .u64 p) {{ ret; }}\n"
        );
        let m = ctx.load_module(ptx.as_bytes()).unwrap();
        let f_gemv = m.get_function("amda_tile_gemv_tn_f16").unwrap();
        let f_os = m.get_function("amda_nccl_xgmi_oneshot_f16").unwrap();
        let f_ra = m.get_function("amda_tp_residual_add_f16").unwrap();
        let f_rn = m.get_function("amda_tp_rmsnorm_f16").unwrap();
        let f_post = m.get_function("post_consumer").unwrap();

        let w = ctx.alloc(4096 * 512 * 2).unwrap();
        let x = ctx.alloc(512 * 2).unwrap();
        let partial = ctx.alloc(4096 * 2).unwrap();
        let ar_out = ctx.alloc(4096 * 2).unwrap();
        let res = ctx.alloc(4096 * 2).unwrap();
        let hidden = ctx.alloc(4096 * 2).unwrap();
        let weight = ctx.alloc(4096 * 2).unwrap();
        let norm = ctx.alloc(4096 * 2).unwrap();

        let mut ka_gemv = vec![0u8; 92];
        ka_gemv[0..8].copy_from_slice(&w.to_le_bytes());
        ka_gemv[8..16].copy_from_slice(&x.to_le_bytes());
        ka_gemv[16..24].copy_from_slice(&partial.to_le_bytes());
        ka_gemv[24..28].copy_from_slice(&4096u32.to_le_bytes());
        ka_gemv[28..32].copy_from_slice(&1u32.to_le_bytes());
        ka_gemv[32..36].copy_from_slice(&512u32.to_le_bytes());
        ka_gemv[36..40].copy_from_slice(&512u32.to_le_bytes());
        ka_gemv[72..76].copy_from_slice(&1u32.to_le_bytes()); // trans_a = OP_T
        ka_gemv[80..84].copy_from_slice(&1.0_f32.to_le_bytes());

        let mut ka_os = vec![0u8; 176];
        ka_os[0..8].copy_from_slice(&partial.to_le_bytes());
        ka_os[8..16].copy_from_slice(&ar_out.to_le_bytes());
        ka_os[16..24].copy_from_slice(&0xDEAD_0000u64.to_le_bytes());
        ka_os[80..88].copy_from_slice(&0xBEEF_0000u64.to_le_bytes());
        ka_os[144..148].copy_from_slice(&0u32.to_le_bytes());
        ka_os[148..152].copy_from_slice(&8u32.to_le_bytes());
        ka_os[152..160].copy_from_slice(&512u64.to_le_bytes()); // 4096 f16 = 512 vec16
        ka_os[168..176].copy_from_slice(&(2 * 1024 * 1024u64).to_le_bytes());

        let mut ka_ra = vec![0u8; 32];
        ka_ra[0..8].copy_from_slice(&hidden.to_le_bytes());
        ka_ra[8..16].copy_from_slice(&ar_out.to_le_bytes());
        ka_ra[16..24].copy_from_slice(&res.to_le_bytes());
        ka_ra[24..32].copy_from_slice(&4096u64.to_le_bytes());

        let mut ka_rn = vec![0u8; 36];
        ka_rn[0..8].copy_from_slice(&norm.to_le_bytes());
        ka_rn[8..16].copy_from_slice(&hidden.to_le_bytes());
        ka_rn[16..24].copy_from_slice(&weight.to_le_bytes());
        ka_rn[24..32].copy_from_slice(&4096u64.to_le_bytes());
        ka_rn[32..36].copy_from_slice(&1e-5_f32.to_le_bytes());

        let ka_post = norm.to_le_bytes().to_vec();

        // 1. Unfused path verifies System acquire/release fences around `amda_nccl_xgmi_oneshot_f16`.
        let mut g4 = ExecutionGraph::new();
        let n0 = g4.add_kernel_node(&f_gemv, [1024, 1, 1], [256, 1, 1], 0, ka_gemv, &[]).unwrap();
        let n1 = g4.add_kernel_node(&f_os, [64, 1, 1], [256, 1, 1], 0, ka_os.clone(), &[n0]).unwrap();
        let n2 = g4.add_kernel_node(&f_ra, [16, 1, 1], [256, 1, 1], 0, ka_ra.clone(), &[n1]).unwrap();
        let n3 = g4.add_kernel_node(&f_rn, [1, 1, 1], [256, 1, 1], 0, ka_rn.clone(), &[n2]).unwrap();
        let _n4 = g4.add_kernel_node(&f_post, [1, 1, 1], [64, 1, 1], 0, ka_post.clone(), &[n3]).unwrap();

        let exec_unfused = ctx.instantiate_graph_with_fusion(&g4, false).unwrap();
        assert_eq!(exec_unfused.fused_pairs(), 0);
        ctx.launch_graph(&exec_unfused, None).unwrap();
        ctx.synchronize().unwrap();
        {
            let mut hdrs = rec.headers.lock().unwrap();
            assert_eq!(hdrs.len(), 5);
            // Packet 0 (`gemv`) releases System for Packet 1 (`oneshot`).
            assert_eq!(hdrs[0].2, FenceScope::System);
            // Packet 1 (`oneshot`) has barrier=true + System acquire & System release.
            assert!(hdrs[1].0);
            assert_eq!(hdrs[1].1, FenceScope::System);
            assert_eq!(hdrs[1].2, FenceScope::System);
            // Packet 2 (`residual_add`) has barrier=true + System acquire after `oneshot`.
            assert!(hdrs[2].0);
            assert_eq!(hdrs[2].1, FenceScope::System);
            hdrs.clear();
        }
        drop(exec_unfused);

        // 2. When LLVM / AOT is available, both 4-node (4->1, fused_pairs=3) and 3-node (3->1, fused_pairs=2) fuse!
        if amda_compiler::LlvmToolchain::discover().has_codegen_tools()
            || amda_compiler::aot_bundle_summary().embedded_entries > 0
        {
            let exec4 = ctx.instantiate_graph_with_fusion(&g4, true).unwrap();
            assert_eq!(exec4.fused_pairs(), 3, "4-node TP sequence must fuse 4->1");
            ctx.launch_graph(&exec4, None).unwrap();
            ctx.synchronize().unwrap();
            {
                let mut hdrs = rec.headers.lock().unwrap();
                assert_eq!(hdrs.len(), 2, "fused TP step + post_consumer = 2 dispatches");
                assert_eq!(hdrs[0], (true, FenceScope::System, FenceScope::System));
                assert!(hdrs[1].0);
                assert_eq!(hdrs[1].1, FenceScope::System);
                hdrs.clear();
            }

            let mut g3 = ExecutionGraph::new();
            let c0 = g3.add_kernel_node(&f_os, [64, 1, 1], [256, 1, 1], 0, ka_os, &[]).unwrap();
            let c1 = g3.add_kernel_node(&f_ra, [16, 1, 1], [256, 1, 1], 0, ka_ra, &[c0]).unwrap();
            let c2 = g3.add_kernel_node(&f_rn, [1, 1, 1], [256, 1, 1], 0, ka_rn, &[c1]).unwrap();
            let _c3 = g3.add_kernel_node(&f_post, [1, 1, 1], [64, 1, 1], 0, ka_post, &[c2]).unwrap();
            let exec3 = ctx.instantiate_graph_with_fusion(&g3, true).unwrap();
            assert_eq!(exec3.fused_pairs(), 2, "3-node TP sequence must fuse 3->1");
        }

        for p in [w, x, partial, ar_out, res, hidden, weight, norm] {
            ctx.free(p).unwrap();
        }
        ctx.unload_module(m).unwrap();
    }

    #[test]
    fn e1d0e16_rms_norm_q8_1_and_mmvq_v3_interception() {
        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx942));
        let rec = RecordingNativeBackend::new(Arc::clone(&mock), 0x9500_0000);
        let rt = Runtime::with_backend(Arc::clone(&rec) as Arc<dyn amda_hal::DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();
        ctx.set_force_mmvq_fastpath(true);

        let rms_name = "_Z12rms_norm_f32IfLi256ELi1ELb1ELb0ELb0ELb0Ef10block_q8_1EvPKT_PS1_iiilllfPKflll5uint3S7_S7_S7_PKT6_lllS7_S7_S7_S7_f20rms_norm_convert_dstIT7_E";
        let qkv_name = "_Z13mul_mat_vec_qIL9ggml_type2ELi1ELb1ELb1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePvS0_j5uint3jjjS7_jjjS7_jjjj";
        let ptx = format!(
            ".version 8.0\n.target sm_61\n.address_size 64\n\
             .visible .entry {rms_name}(\
               .param .u64 p0, .param .u64 p1, .param .u32 p2, .param .u32 p3, .param .u32 p4,\
               .param .u64 p5, .param .u64 p6, .param .u64 p7, .param .f32 p8,\
               .param .u64 p9, .param .u64 p10, .param .u64 p11, .param .u64 p12,\
               .param .align 4 .b8 p13[12], .param .align 4 .b8 p14[12], .param .align 4 .b8 p15[12], .param .align 4 .b8 p16[12],\
               .param .u64 p17, .param .u64 p18, .param .u64 p19, .param .u64 p20,\
               .param .align 4 .b8 p21[12], .param .align 4 .b8 p22[12], .param .align 4 .b8 p23[12], .param .align 4 .b8 p24[12],\
               .param .f32 p25, .param .align 8 .b8 p26[32]\
             ) {{ ret; }}\n\
             .visible .entry {qkv_name}(\
               .param .u64 vx, .param .u64 vy, .param .u64 ids,\
               .param .align 8 .b8 fus[80], .param .u64 dst, .param .u32 td,\
               .param .u32 ncols_x, .param .align 4 .b8 nch[12],\
               .param .u32 srx, .param .u32 scy, .param .u32 scd,\
               .param .align 4 .b8 cr[12], .param .u32 scx, .param .u32 scyy, .param .u32 scdd,\
               .param .align 4 .b8 sr[12], .param .u32 ssx, .param .u32 ssy, .param .u32 ssd,\
               .param .u32 isd\
             ) {{ ret; }}\n"
        );
        let m = ctx.load_module(ptx.as_bytes()).unwrap();
        let f_rms = m.get_function(rms_name).unwrap();
        let f_qkv = m.get_function(qkv_name).unwrap();

        let x = ctx.alloc(896 * 4).unwrap();
        let w_mul = ctx.alloc(896 * 4).unwrap();
        let dst_f32 = ctx.alloc(896 * 4).unwrap();
        let vy_q8 = ctx.alloc((896 / 32) * 36).unwrap();
        let wq = ctx.alloc((896 / 32) * 18 * 896).unwrap();
        let wk = ctx.alloc((896 / 32) * 18 * 128).unwrap();
        let wv = ctx.alloc((896 / 32) * 18 * 128).unwrap();
        let dq = ctx.alloc(896 * 4).unwrap();
        let dk = ctx.alloc(128 * 4).unwrap();
        let dv = ctx.alloc(128 * 4).unwrap();

        let write_field = |buf: &mut [u8], meta: &amda_elf::KernelMetadata, idx: usize, bytes: &[u8]| {
            let off = meta.args[idx].offset as usize;
            buf[off..off + bytes.len()].copy_from_slice(bytes);
        };
        let rms_meta = &f_rms.metadata;
        let mut ka_rms = vec![0u8; rms_meta.kernarg_segment_size as usize];
        write_field(&mut ka_rms, rms_meta, 0, &x.to_le_bytes());
        write_field(&mut ka_rms, rms_meta, 1, &dst_f32.to_le_bytes());
        write_field(&mut ka_rms, rms_meta, 2, &896u32.to_le_bytes());
        write_field(&mut ka_rms, rms_meta, 3, &1u32.to_le_bytes());
        write_field(&mut ka_rms, rms_meta, 4, &1u32.to_le_bytes());
        write_field(&mut ka_rms, rms_meta, 5, &896u64.to_le_bytes());
        write_field(&mut ka_rms, rms_meta, 8, &1e-6_f32.to_le_bytes());
        write_field(&mut ka_rms, rms_meta, 9, &w_mul.to_le_bytes());
        write_field(&mut ka_rms, rms_meta, 10, &896u64.to_le_bytes());
        let m_nc = rms_meta.args[13].offset as usize + 8;
        ka_rms[m_nc..m_nc + 4].copy_from_slice(&896u32.to_le_bytes());
        let m_nr = rms_meta.args[14].offset as usize + 8;
        ka_rms[m_nr..m_nr + 4].copy_from_slice(&1u32.to_le_bytes());
        let conv_off = rms_meta.args[26].offset as usize;
        ka_rms[conv_off..conv_off + 8].copy_from_slice(&vy_q8.to_le_bytes());
        ka_rms[conv_off + 8..conv_off + 16].copy_from_slice(&(896u64 / 32).to_le_bytes());

        let qkv_meta = &f_qkv.metadata;
        let make_mmvq_ka = |vx: u64, dst: u64, nrows_dst: u32| {
            let mut ka = vec![0u8; qkv_meta.kernarg_segment_size as usize];
            write_field(&mut ka, qkv_meta, 0, &vx.to_le_bytes());
            write_field(&mut ka, qkv_meta, 1, &vy_q8.to_le_bytes());
            write_field(&mut ka, qkv_meta, 4, &dst.to_le_bytes());
            write_field(&mut ka, qkv_meta, 5, &0u32.to_le_bytes()); // GGML_TYPE_F32
            write_field(&mut ka, qkv_meta, 6, &896u32.to_le_bytes());
            write_field(&mut ka, qkv_meta, 8, &28u32.to_le_bytes()); // stride_row_x = 896 / 32
            write_field(&mut ka, qkv_meta, 10, &nrows_dst.to_le_bytes());
            let cr_off = qkv_meta.args[11].offset as usize + 8;
            ka[cr_off..cr_off + 4].copy_from_slice(&1u32.to_le_bytes());
            let sr_off = qkv_meta.args[15].offset as usize + 8;
            ka[sr_off..sr_off + 4].copy_from_slice(&1u32.to_le_bytes());
            ka
        };

        let mut g = ExecutionGraph::new();
        let n_rms = g.add_kernel_node(&f_rms, [1, 1, 1], [256, 1, 1], 0, ka_rms, &[]).unwrap();
        let n_q = g.add_kernel_node(&f_qkv, [448, 1, 1], [32, 2, 1], 0, make_mmvq_ka(wq, dq, 896), &[n_rms]).unwrap();
        let n_k = g.add_kernel_node(&f_qkv, [64, 1, 1], [32, 2, 1], 0, make_mmvq_ka(wk, dk, 128), &[n_q]).unwrap();
        let _n_v = g.add_kernel_node(&f_qkv, [64, 1, 1], [32, 2, 1], 0, make_mmvq_ka(wv, dv, 128), &[n_k]).unwrap();

        let exec = ctx.instantiate_graph_with_fusion(&g, true).unwrap();
        // Q+K+V horizontally fuse (3->1 => fused_pairs == 2) AND rms_norm<block_q8_1> uses native `amda_ggml_rms_norm_q8_1`.
        assert_eq!(exec.fused_pairs(), 2, "e1d0e16 QKV mmvq must fuse cleanly");
        ctx.launch_graph(&exec, None).unwrap();
        ctx.synchronize().unwrap();
        let dispatches = rec.dispatched.lock().unwrap().clone();
        assert!(
            dispatches.iter().any(|(d, _)| d == "amda_ggml_rms_norm_q8_1"),
            "expected native amda_ggml_rms_norm_q8_1, got {dispatches:?}"
        );
        assert!(
            dispatches.iter().any(|(d, _)| d.starts_with("amda_ggml_mmvq_qkv3_")),
            "expected native amda_ggml_mmvq_qkv3, got {dispatches:?}"
        );
        let _ = n_q;

        for p in [x, w_mul, vy_q8, wq, wk, wv, dq, dk, dv] {
            ctx.free(p).unwrap();
        }
        ctx.unload_module(m).unwrap();
    }

    #[test]
    fn test_event_wait_retires_signal_until_waiter_completes() {
        use amda_elf::KernelMetadata;
        use amda_hal::{
            AqlPacketType, BarrierAndPacket, CodeObjectId, DeviceBackend, DeviceInfo, FenceScope,
            HalError, KernelHandle, QueueId, SignalId,
        };
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Arc, Mutex,
        };

        struct DeferredBarrierBackend {
            inner: MockBackend,
            defer_barriers: AtomicBool,
            barriers: Mutex<Vec<BarrierAndPacket>>,
            barrier_headers: Mutex<Vec<(FenceScope, FenceScope)>>,
        }

        impl DeviceBackend for DeferredBarrierBackend {
            fn devices(&self) -> &[DeviceInfo] { self.inner.devices() }
            fn alloc_vram(&self, d: usize, s: usize, a: usize) -> Result<u64, HalError> { self.inner.alloc_vram(d, s, a) }
            fn free_vram(&self, d: usize, p: u64) -> Result<(), HalError> { self.inner.free_vram(d, p) }
            fn copy_htod(&self, d: usize, dst: u64, src: &[u8]) -> Result<(), HalError> { self.inner.copy_htod(d, dst, src) }
            fn copy_dtoh(&self, d: usize, dst: &mut [u8], src: u64) -> Result<(), HalError> { self.inner.copy_dtoh(d, dst, src) }
            fn copy_dtod(&self, d: usize, dst: u64, src: u64, len: usize) -> Result<(), HalError> { self.inner.copy_dtod(d, dst, src, len) }
            fn load_code_object(&self, d: usize, hsaco: &[u8]) -> Result<CodeObjectId, HalError> { self.inner.load_code_object(d, hsaco) }
            fn unload_code_object(&self, o: CodeObjectId) -> Result<(), HalError> { self.inner.unload_code_object(o) }
            fn get_kernel(&self, o: CodeObjectId, n: &str) -> Result<(KernelHandle, KernelMetadata), HalError> { self.inner.get_kernel(o, n) }
            fn create_queue(&self, d: usize, s: usize) -> Result<QueueId, HalError> { self.inner.create_queue(d, s) }
            fn destroy_queue(&self, q: QueueId) -> Result<(), HalError> { self.inner.destroy_queue(q) }
            fn create_signal(&self, iv: i64) -> Result<SignalId, HalError> { self.inner.create_signal(iv) }
            fn destroy_signal(&self, s: SignalId) -> Result<(), HalError> { self.inner.destroy_signal(s) }
            fn signal_load(&self, s: SignalId) -> Result<i64, HalError> { self.inner.signal_load(s) }
            fn signal_store(&self, s: SignalId, v: i64) -> Result<(), HalError> { self.inner.signal_store(s, v) }
            fn signal_wait(&self, s: SignalId, exp: i64) -> Result<(), HalError> { self.inner.signal_wait(s, exp) }
            fn submit_aql_packet(&self, q: QueueId, pkt: &[u8; 64]) -> Result<(), HalError> {
                let (pt, _, acq, rel) =
                    amda_hal::decode_aql_header(u16::from_le_bytes([pkt[0], pkt[1]]));
                if pt == AqlPacketType::BarrierAnd as u8 && self.defer_barriers.load(Ordering::Relaxed) {
                    let bp = BarrierAndPacket::from_bytes(pkt);
                    self.barriers.lock().unwrap().push(bp);
                    self.barrier_headers.lock().unwrap().push((acq, rel));
                    return Ok(());
                }
                self.inner.submit_aql_packet(q, pkt)
            }
        }

        let backend = Arc::new(DeferredBarrierBackend {
            inner: MockBackend::with_isa(IsaTarget::Gfx942),
            defer_barriers: AtomicBool::new(true),
            barriers: Mutex::new(Vec::new()),
            barrier_headers: Mutex::new(Vec::new()),
        });
        let rt = Runtime::with_backend(backend.clone());
        let ctx = rt.create_context(0).unwrap();
        let stream_a = ctx.create_stream(0).unwrap();
        let stream_b = ctx.create_stream(0).unwrap();
        let ev = ctx.create_event(0).unwrap();

        // 1. Record event on stream A; its signal remains in flight (`== 1`).
        ctx.record_event(&ev, Some(stream_a)).unwrap();
        let sig1 = ev.current_signal_id().expect("recorded sig1");
        assert_eq!(backend.signal_load(sig1).unwrap(), 1);

        // 2. Stream B waits on the in-flight event -> gets a dedicated `done_sig` on BarrierAnd.
        ctx.stream_wait_event(Some(stream_b), &ev).unwrap();
        let (done_sig1, rec_hdr, wait_hdr) = {
            let barriers = backend.barriers.lock().unwrap();
            let hdrs = backend.barrier_headers.lock().unwrap();
            assert_eq!(barriers.len(), 2);
            assert_eq!(barriers[1].dep_signal[0], sig1.0);
            assert_ne!(barriers[1].completion_signal, 0);
            (SignalId(barriers[1].completion_signal), hdrs[0], hdrs[1])
        };
        assert_eq!(rec_hdr, (FenceScope::None, FenceScope::System));
        assert_eq!(wait_hdr, (FenceScope::System, FenceScope::None));

        // 3. Complete `sig1` while `done_sig1` is STILL pending (`== 1`), then re-record `ev`.
        // Must retire `sig1` rather than resetting `sig1` to 1 in place (no ABA reuse!).
        backend.signal_store(sig1, 0).unwrap();
        ctx.record_event(&ev, Some(stream_a)).unwrap();
        let sig2 = ev.current_signal_id().expect("recorded sig2");
        assert_ne!(sig2, sig1, "sig1 must stay retired while waiter done_sig1 is in flight");
        assert_eq!(backend.signal_load(sig1).unwrap(), 0);

        // 4. Complete `sig2`, `done_sig1`, and allow Context drop to synchronize cleanly.
        backend.signal_store(sig2, 0).unwrap();
        backend.signal_store(done_sig1, 0).unwrap();
        backend.defer_barriers.store(false, Ordering::Relaxed);
        ctx.destroy_event(ev).unwrap();
        ctx.destroy_stream(stream_b).unwrap();
        ctx.destroy_stream(stream_a).unwrap();
    }

    #[test]
    fn m10_fill_bool_byte_store_and_effective_group_segment_size() {
        assert_eq!(crate::module::effective_group_segment_size(64, 0), 64);
        assert_eq!(crate::module::effective_group_segment_size(64, 512), 576);
        assert_eq!(crate::module::effective_group_segment_size(8, 512), 528);

        let fill_bool_ptx = concat!(
            ".version 8.5\n",
            ".target sm_89\n",
            ".address_size 64\n",
            ".visible .entry fill_bool(\n",
            "    .param .u32 p0,\n",
            "    .param .align 1 .b8 p1[1],\n",
            "    .param .align 8 .b8 p2[8]\n",
            ") {\n",
            "    .reg .pred %p<2>;\n",
            "    .reg .b16 %rs<2>;\n",
            "    .reg .b32 %r<4>;\n",
            "    .reg .b64 %rd<6>;\n",
            "    ld.param.u64 %rd2, [p2];\n",
            "    ld.param.u32 %r1, [p0];\n",
            "    ld.param.u8 %rs1, [p1];\n",
            "    cvta.to.global.u64 %rd1, %rd2;\n",
            "    mov.u32 %r2, %tid.x;\n",
            "    setp.ge.s32 %p1, %r2, %r1;\n",
            "    @%p1 bra $L_DONE;\n",
            "    cvt.u64.u32 %rd3, %r2;\n",
            "    add.s64 %rd4, %rd1, %rd3;\n",
            "    st.global.u8 [%rd4], %rs1;\n",
            "$L_DONE:\n",
            "    ret;\n",
            "}\n",
        );

        let rt = Runtime::with_backend(Arc::new(MockBackend::with_isa(IsaTarget::Gfx942)));
        let ctx = rt.create_context(0).unwrap();
        let d_out = ctx.alloc(16).unwrap();
        ctx.copy_htod(d_out, &[0xAAu8; 16]).unwrap();

        let module = ctx.load_module(fill_bool_ptx.as_bytes()).unwrap();
        let func = module.get_function("fill_bool").unwrap();
        let n_arg = 7u32.to_le_bytes();
        let val_arg = [1u8];
        let ptr_arg = d_out.to_le_bytes();
        ctx.launch_kernel(
            &func,
            [1, 1, 1],
            [32, 1, 1],
            0,
            None,
            &[&n_arg, &val_arg, &ptr_arg],
        )
        .unwrap();
        ctx.synchronize().unwrap();

        let mut host = [0u8; 16];
        ctx.copy_dtoh(&mut host, d_out).unwrap();
        assert_eq!(&host[..7], &[1u8; 7]);
        assert_eq!(&host[7..], &[0xAAu8; 9]);

        ctx.free(d_out).unwrap();
        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn gpu_profiler_disabled_leaves_async_completion_signal_zero() {
        use amda_hal::{
            AqlPacketType, CodeObjectId, DeviceBackend, DeviceInfo, HalError,
            KernelDispatchPacket, KernelHandle, QueueId, SignalId,
        };
        use std::sync::Mutex;

        struct CapturingBackend {
            inner: MockBackend,
            seen_signals: Mutex<Vec<u64>>,
        }

        impl DeviceBackend for CapturingBackend {
            fn devices(&self) -> &[DeviceInfo] {
                self.inner.devices()
            }
            fn alloc_vram(&self, d: usize, s: usize, a: usize) -> Result<u64, HalError> {
                self.inner.alloc_vram(d, s, a)
            }
            fn free_vram(&self, d: usize, p: u64) -> Result<(), HalError> {
                self.inner.free_vram(d, p)
            }
            fn copy_htod(&self, d: usize, dst: u64, src: &[u8]) -> Result<(), HalError> {
                self.inner.copy_htod(d, dst, src)
            }
            fn copy_dtoh(&self, d: usize, dst: &mut [u8], src: u64) -> Result<(), HalError> {
                self.inner.copy_dtoh(d, dst, src)
            }
            fn copy_dtod(&self, d: usize, dst: u64, src: u64, len: usize) -> Result<(), HalError> {
                self.inner.copy_dtod(d, dst, src, len)
            }
            fn create_queue(&self, d: usize, r: usize) -> Result<QueueId, HalError> {
                self.inner.create_queue(d, r)
            }
            fn destroy_queue(&self, q: QueueId) -> Result<(), HalError> {
                self.inner.destroy_queue(q)
            }
            fn create_signal(&self, v: i64) -> Result<SignalId, HalError> {
                self.inner.create_signal(v)
            }
            fn destroy_signal(&self, s: SignalId) -> Result<(), HalError> {
                self.inner.destroy_signal(s)
            }
            fn signal_store(&self, s: SignalId, v: i64) -> Result<(), HalError> {
                self.inner.signal_store(s, v)
            }
            fn signal_load(&self, s: SignalId) -> Result<i64, HalError> {
                self.inner.signal_load(s)
            }
            fn signal_wait(&self, s: SignalId, e: i64) -> Result<(), HalError> {
                self.inner.signal_wait(s, e)
            }
            fn signal_timestamps_ns(&self, s: SignalId) -> Result<Option<(u64, u64)>, HalError> {
                self.inner.signal_timestamps_ns(s)
            }
            fn load_code_object(&self, d: usize, h: &[u8]) -> Result<CodeObjectId, HalError> {
                self.inner.load_code_object(d, h)
            }
            fn unload_code_object(&self, o: CodeObjectId) -> Result<(), HalError> {
                self.inner.unload_code_object(o)
            }
            fn get_kernel(
                &self,
                o: CodeObjectId,
                n: &str,
            ) -> Result<(KernelHandle, amda_elf::KernelMetadata), HalError> {
                self.inner.get_kernel(o, n)
            }
            fn submit_aql_packet(&self, q: QueueId, p: &[u8; 64]) -> Result<(), HalError> {
                let pkt = KernelDispatchPacket::from_bytes(p);
                let pkt_type = pkt.header & 0xFF;
                if pkt_type == AqlPacketType::KernelDispatch as u16 {
                    self.seen_signals
                        .lock()
                        .unwrap()
                        .push(pkt.completion_signal);
                }
                self.inner.submit_aql_packet(q, p)
            }
        }

        // Skip only if the test runner itself exported AMDA_PROFILE=1.
        if gpu_profile_enabled() {
            return;
        }
        let backend = Arc::new(CapturingBackend {
            inner: MockBackend::with_isa(IsaTarget::Gfx942),
            seen_signals: Mutex::new(Vec::new()),
        });
        let rt = Runtime::with_backend(backend.clone());
        let ctx = rt.create_context(0).unwrap();
        let n = 4usize;
        let a = ctx.alloc(n * 4).unwrap();
        let b = ctx.alloc(n * 4).unwrap();
        let c = ctx.alloc(n * 4).unwrap();
        let module = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let func = module.get_function("vector_add").unwrap();

        let n_arg = (n as u32).to_le_bytes();
        ctx.launch_kernel(
            &func,
            [1, 1, 1],
            [32, 1, 1],
            0,
            None,
            &[
                &a.to_le_bytes(),
                &b.to_le_bytes(),
                &c.to_le_bytes(),
                &n_arg,
            ],
        )
        .unwrap();
        ctx.synchronize().unwrap();

        let seen = backend.seen_signals.lock().unwrap().clone();
        assert_eq!(seen, vec![0]);

        ctx.free(a).unwrap();
        ctx.free(b).unwrap();
        ctx.free(c).unwrap();
        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn gpu_profiler_records_mock_backend_dispatches_via_lazy_ring() {
        let backend = Arc::new(MockBackend::with_isa(IsaTarget::Gfx942));
        let rt = Runtime::with_backend(backend);
        let ctx = rt.create_context(0).unwrap();
        let sink = Arc::new(std::sync::Mutex::new(GpuProfilerState::new()));
        ctx.set_test_profiler(Some(Arc::clone(&sink)));

        let n = 64usize;
        let bytes = n * 4;
        let a = ctx.alloc(bytes).unwrap();
        let b = ctx.alloc(bytes).unwrap();
        let c = ctx.alloc(bytes).unwrap();
        let module = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let func = module.get_function("vector_add").unwrap();
        let n_arg = (n as u32).to_le_bytes();

        // Dispatch more than PROFILE_RING_CAP launches to exercise ring eviction & signal reuse.
        let launches = PROFILE_RING_CAP + 8;
        for _ in 0..launches {
            ctx.launch_kernel(
                &func,
                [2, 1, 1],
                [32, 1, 1],
                256,
                None,
                &[
                    &a.to_le_bytes(),
                    &b.to_le_bytes(),
                    &c.to_le_bytes(),
                    &n_arg,
                ],
            )
            .unwrap();
        }
        ctx.synchronize().unwrap();

        let st = sink.lock().unwrap();
        assert_eq!(st.total_launches(), launches as u64);
        let rows = st.sorted_rows();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].key.name, "vector_add");
        assert_eq!(rows[0].key.orig_name, None);
        assert_eq!(rows[0].key.grid, [2, 1, 1]);
        assert_eq!(rows[0].key.block, [32, 1, 1]);
        assert_eq!(rows[0].key.lds_bytes, 256);
        assert_eq!(rows[0].stats.launches, launches as u64);
        let table = st.format_table(PROFILE_TOP_N);
        assert!(table.contains("vector_add"));
        assert!(table.contains("256B"));
        drop(st);

        ctx.set_test_profiler(None);
        ctx.free(a).unwrap();
        ctx.free(b).unwrap();
        ctx.free(c).unwrap();
        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn gpu_profiler_handles_backend_without_timestamps_safely() {
        use amda_hal::{
            CodeObjectId, DeviceBackend, DeviceInfo, HalError, KernelHandle, QueueId, SignalId,
        };

        struct NoTimestampBackend(MockBackend);
        impl DeviceBackend for NoTimestampBackend {
            fn devices(&self) -> &[DeviceInfo] {
                self.0.devices()
            }
            fn alloc_vram(&self, d: usize, s: usize, a: usize) -> Result<u64, HalError> {
                self.0.alloc_vram(d, s, a)
            }
            fn free_vram(&self, d: usize, p: u64) -> Result<(), HalError> {
                self.0.free_vram(d, p)
            }
            fn copy_htod(&self, d: usize, dst: u64, src: &[u8]) -> Result<(), HalError> {
                self.0.copy_htod(d, dst, src)
            }
            fn copy_dtoh(&self, d: usize, dst: &mut [u8], src: u64) -> Result<(), HalError> {
                self.0.copy_dtoh(d, dst, src)
            }
            fn copy_dtod(&self, d: usize, dst: u64, src: u64, len: usize) -> Result<(), HalError> {
                self.0.copy_dtod(d, dst, src, len)
            }
            fn create_queue(&self, d: usize, r: usize) -> Result<QueueId, HalError> {
                self.0.create_queue(d, r)
            }
            fn destroy_queue(&self, q: QueueId) -> Result<(), HalError> {
                self.0.destroy_queue(q)
            }
            fn create_signal(&self, v: i64) -> Result<SignalId, HalError> {
                self.0.create_signal(v)
            }
            fn destroy_signal(&self, s: SignalId) -> Result<(), HalError> {
                self.0.destroy_signal(s)
            }
            fn signal_store(&self, s: SignalId, v: i64) -> Result<(), HalError> {
                self.0.signal_store(s, v)
            }
            fn signal_load(&self, s: SignalId) -> Result<i64, HalError> {
                self.0.signal_load(s)
            }
            fn signal_wait(&self, s: SignalId, e: i64) -> Result<(), HalError> {
                self.0.signal_wait(s, e)
            }
            fn signal_timestamps_ns(&self, _s: SignalId) -> Result<Option<(u64, u64)>, HalError> {
                Ok(None)
            }
            fn load_code_object(&self, d: usize, h: &[u8]) -> Result<CodeObjectId, HalError> {
                self.0.load_code_object(d, h)
            }
            fn unload_code_object(&self, o: CodeObjectId) -> Result<(), HalError> {
                self.0.unload_code_object(o)
            }
            fn get_kernel(
                &self,
                o: CodeObjectId,
                n: &str,
            ) -> Result<(KernelHandle, amda_elf::KernelMetadata), HalError> {
                self.0.get_kernel(o, n)
            }
            fn submit_aql_packet(&self, q: QueueId, p: &[u8; 64]) -> Result<(), HalError> {
                self.0.submit_aql_packet(q, p)
            }
        }

        let rt = Runtime::with_backend(Arc::new(NoTimestampBackend(MockBackend::with_isa(
            IsaTarget::Gfx942,
        ))));
        let ctx = rt.create_context(0).unwrap();
        let sink = Arc::new(std::sync::Mutex::new(GpuProfilerState::new()));
        ctx.set_test_profiler(Some(Arc::clone(&sink)));

        let a = ctx.alloc(16).unwrap();
        let b = ctx.alloc(16).unwrap();
        let c = ctx.alloc(16).unwrap();
        let module = ctx.load_module(VEC_ADD_PTX.as_bytes()).unwrap();
        let func = module.get_function("vector_add").unwrap();
        let n_arg = 4u32.to_le_bytes();
        ctx.launch_kernel(
            &func,
            [1, 1, 1],
            [32, 1, 1],
            0,
            None,
            &[
                &a.to_le_bytes(),
                &b.to_le_bytes(),
                &c.to_le_bytes(),
                &n_arg,
            ],
        )
        .unwrap();
        ctx.synchronize().unwrap();

        let st = sink.lock().unwrap();
        assert_eq!(st.total_launches(), 1);
        let rows = st.sorted_rows();
        assert_eq!(rows[0].stats.total_ns, 0);
        assert_eq!(rows[0].stats.hw_timed_launches, 0);
        drop(st);

        ctx.set_test_profiler(None);
        ctx.free(a).unwrap();
        ctx.free(b).unwrap();
        ctx.free(c).unwrap();
        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn quantize_mmq_q8_1_d4_parses_and_intercepts_from_v23_aot() {
        use amda_hal::{
            CodeObjectId, DeviceBackend, DeviceInfo, HalError, KernelHandle, QueueId, SignalId,
        };
        struct HsacoMetaBackend {
            inner: MockBackend,
            objs: std::sync::Mutex<std::collections::HashMap<CodeObjectId, amda_elf::HsacoImage>>,
            launched_handles: std::sync::Mutex<Vec<u64>>,
        }
        impl DeviceBackend for HsacoMetaBackend {
            fn devices(&self) -> &[DeviceInfo] {
                self.inner.devices()
            }
            fn alloc_vram(&self, d: usize, s: usize, a: usize) -> Result<u64, HalError> {
                self.inner.alloc_vram(d, s, a)
            }
            fn free_vram(&self, d: usize, p: u64) -> Result<(), HalError> {
                self.inner.free_vram(d, p)
            }
            fn copy_htod(&self, d: usize, dst: u64, src: &[u8]) -> Result<(), HalError> {
                self.inner.copy_htod(d, dst, src)
            }
            fn copy_dtoh(&self, d: usize, dst: &mut [u8], src: u64) -> Result<(), HalError> {
                self.inner.copy_dtoh(d, dst, src)
            }
            fn copy_dtod(&self, d: usize, dst: u64, src: u64, len: usize) -> Result<(), HalError> {
                self.inner.copy_dtod(d, dst, src, len)
            }
            fn create_queue(&self, d: usize, r: usize) -> Result<QueueId, HalError> {
                self.inner.create_queue(d, r)
            }
            fn destroy_queue(&self, q: QueueId) -> Result<(), HalError> {
                self.inner.destroy_queue(q)
            }
            fn create_signal(&self, v: i64) -> Result<SignalId, HalError> {
                self.inner.create_signal(v)
            }
            fn destroy_signal(&self, s: SignalId) -> Result<(), HalError> {
                self.inner.destroy_signal(s)
            }
            fn signal_store(&self, s: SignalId, v: i64) -> Result<(), HalError> {
                self.inner.signal_store(s, v)
            }
            fn signal_load(&self, s: SignalId) -> Result<i64, HalError> {
                self.inner.signal_load(s)
            }
            fn signal_wait(&self, s: SignalId, e: i64) -> Result<(), HalError> {
                self.inner.signal_wait(s, e)
            }
            fn load_code_object(&self, d: usize, h: &[u8]) -> Result<CodeObjectId, HalError> {
                if let Ok(img) = amda_elf::parse_hsaco(h) {
                    if img.kernels.len() > 10 {
                        let id = CodeObjectId(0xA000_0000 + self.objs.lock().unwrap().len() as u64);
                        self.objs.lock().unwrap().insert(id, img);
                        return Ok(id);
                    }
                }
                self.inner.load_code_object(d, h)
            }
            fn unload_code_object(&self, o: CodeObjectId) -> Result<(), HalError> {
                if self.objs.lock().unwrap().remove(&o).is_some() {
                    return Ok(());
                }
                self.inner.unload_code_object(o)
            }
            fn get_kernel(
                &self,
                o: CodeObjectId,
                n: &str,
            ) -> Result<(KernelHandle, amda_elf::KernelMetadata), HalError> {
                if let Some(img) = self.objs.lock().unwrap().get(&o) {
                    if let Some((idx, k)) = img.kernels.iter().enumerate().find(|(_, k)| k.name == n)
                    {
                        return Ok((KernelHandle(0xB000_0000 + idx as u64), k.clone()));
                    }
                    return Err(HalError::KernelNotFound(n.to_owned()));
                }
                self.inner.get_kernel(o, n)
            }
            fn submit_aql_packet(&self, q: QueueId, p: &[u8; 64]) -> Result<(), HalError> {
                let handle = u64::from_le_bytes(p[32..40].try_into().unwrap());
                if (0xB000_0000..0xC000_0000).contains(&handle) {
                    self.launched_handles.lock().unwrap().push(handle);
                    let sig = u64::from_le_bytes(p[56..64].try_into().unwrap());
                    if sig != 0 {
                        let _ = self.inner.signal_store(SignalId(sig), 0);
                    }
                    return Ok(());
                }
                self.inner.submit_aql_packet(q, p)
            }
        }

        let backend = Arc::new(HsacoMetaBackend {
            inner: MockBackend::with_isa(IsaTarget::Gfx942),
            objs: std::sync::Mutex::new(std::collections::HashMap::new()),
            launched_handles: std::sync::Mutex::new(Vec::new()),
        });
        let rt = Runtime::with_backend(backend.clone());
        let ctx = rt.create_context(0).unwrap();
        ctx.set_force_mmvq_fastpath(true);

        let sym_d4 = "_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii";
        let sym_d4_fanout =
            "_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb1EEvPKT_PKiPvllllliii";
        let sym_ds4 = "_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout1ELb0EEvPKT_PKiPvllllliii";
        let ptx = format!(
            ".version 8.0\n.target sm_80\n.address_size 64\n\
             .visible .entry {sym_d4}(\n\
               .param .u64 q0, .param .u64 q1, .param .u64 q2, .param .u64 q3,\n\
               .param .u64 q4, .param .u64 q5, .param .u64 q6, .param .u64 q7,\n\
               .param .u32 q8, .param .u32 q9, .param .u32 q10\n\
             ) {{ ret; }}\n\
             .visible .entry {sym_d4_fanout}(\n\
               .param .u64 q0, .param .u64 q1, .param .u64 q2, .param .u64 q3,\n\
               .param .u64 q4, .param .u64 q5, .param .u64 q6, .param .u64 q7,\n\
               .param .u32 q8, .param .u32 q9, .param .u32 q10\n\
             ) {{ ret; }}\n\
             .visible .entry {sym_ds4}(\n\
               .param .u64 q0, .param .u64 q1, .param .u64 q2, .param .u64 q3,\n\
               .param .u64 q4, .param .u64 q5, .param .u64 q6, .param .u64 q7,\n\
               .param .u32 q8, .param .u32 q9, .param .u32 q10\n\
             ) {{ ret; }}\n"
        );
        let module = ctx.load_module(ptx.as_bytes()).unwrap();
        let f_d4 = module.get_function(sym_d4).unwrap();
        let f_d4_fanout = module.get_function(sym_d4_fanout).unwrap();
        let f_ds4 = module.get_function(sym_ds4).unwrap();
        assert_eq!(
            f_d4.quantize_mmq_symbol,
            Some(amda_compiler::ParsedGgmlQuantizeMmqSymbol {
                ds_layout: 0,
                scatter: false,
            })
        );
        assert_eq!(
            f_d4_fanout.quantize_mmq_symbol,
            Some(amda_compiler::ParsedGgmlQuantizeMmqSymbol {
                ds_layout: 0,
                scatter: true,
            })
        );
        assert_eq!(f_ds4.quantize_mmq_symbol, None);

        // Embedded v23 AOT includes `amda_ggml_quantize_mmq_q8_1_d4`: verify the table entry
        // loads and dispatches cleanly for both ids == NULL and ids != NULL (ELb0E, arg[10] == 0).
        let x = ctx.alloc(512 * 4 * 4).unwrap();
        let ids = ctx.alloc(4 * 4).unwrap();
        let vy = ctx.alloc(4 * 4 * 144).unwrap();
        ctx.launch_kernel(
            &f_d4,
            [4, 1, 1],
            [128, 1, 1],
            0,
            None,
            &[
                &x.to_le_bytes(),
                &0u64.to_le_bytes(),
                &vy.to_le_bytes(),
                &512u64.to_le_bytes(),
                &512u64.to_le_bytes(),
                &2048u64.to_le_bytes(),
                &0u64.to_le_bytes(),
                &512u64.to_le_bytes(),
                &4u32.to_le_bytes(),
                &1u32.to_le_bytes(),
                &0u32.to_le_bytes(),
            ],
        )
        .unwrap();
        // ELb0E with ids != NULL (live Qwen4 shape 2 pattern) dispatches through v23 `d4`.
        ctx.launch_kernel(
            &f_d4,
            [4, 1, 1],
            [128, 1, 1],
            0,
            None,
            &[
                &x.to_le_bytes(),
                &ids.to_le_bytes(),
                &vy.to_le_bytes(),
                &512u64.to_le_bytes(),
                &512u64.to_le_bytes(),
                &4096u64.to_le_bytes(),
                &2_097_152u64.to_le_bytes(),
                &512u64.to_le_bytes(),
                &4u32.to_le_bytes(),
                &1u32.to_le_bytes(),
                &0u32.to_le_bytes(),
            ],
        )
        .unwrap();
        // ELb1E (scatter=true) falls back safely while embedded v23 lacks `d4_fanout`.
        ctx.launch_kernel(
            &f_d4_fanout,
            [4, 1, 1],
            [128, 1, 1],
            0,
            None,
            &[
                &x.to_le_bytes(),
                &ids.to_le_bytes(),
                &vy.to_le_bytes(),
                &512u64.to_le_bytes(),
                &0u64.to_le_bytes(),
                &512u64.to_le_bytes(),
                &0u64.to_le_bytes(),
                &512u64.to_le_bytes(),
                &32u32.to_le_bytes(),
                &1u32.to_le_bytes(),
                &8u32.to_le_bytes(),
            ],
        )
        .unwrap();
        ctx.synchronize().unwrap();
        let table = ctx.mmvq_native_table().expect("v24 native table loads");
        let qmmq_entry = table
            .quantize_mmq_q8_1_d4
            .as_ref()
            .expect("v24 AOT must include quantize_mmq_q8_1_d4");
        let fanout_entry = table
            .quantize_mmq_q8_1_d4_fanout
            .as_ref()
            .expect("v24 AOT must include quantize_mmq_q8_1_d4_fanout");
        assert!(table.mm_ids_helper_8.is_some());
        assert!(table.dsv4_hc_pre_w64.is_some());
        assert!(table.dsv4_hc_post_w64.is_some());
        assert!(table.concat_non_cont_u32_t0.is_some());
        // `launched_handles` records only native AOT handles (0xB000_0000..0xC000_0000):
        // both `ELb0E` launches hit `d4` and `ELb1E` hits `d4_fanout`.
        assert_eq!(
            backend.launched_handles.lock().unwrap().as_slice(),
            &[qmmq_entry.handle.0, qmmq_entry.handle.0, fanout_entry.handle.0]
        );

        ctx.free(x).unwrap();
        ctx.free(ids).unwrap();
        ctx.free(vy).unwrap();
        ctx.unload_module(module).unwrap();
    }

    static Q8_1_FUSION_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct EnvVarGuard {
        key: &'static str,
        prev: Option<std::ffi::OsString>,
    }

    impl EnvVarGuard {
        fn set(key: &'static str, val: &str) -> Self {
            let prev = std::env::var_os(key);
            std::env::set_var(key, val);
            Self { key, prev }
        }

        fn remove(key: &'static str) -> Self {
            let prev = std::env::var_os(key);
            std::env::remove_var(key);
            Self { key, prev }
        }
    }

    impl Drop for EnvVarGuard {
        fn drop(&mut self) {
            match self.prev.take() {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }

    type RecordedDispatch = (String, [u32; 3], [u32; 3], u32, Vec<u8>);

    struct Track2PacketRecorder {
        inner: Arc<MockBackend>,
        next_id: std::sync::atomic::AtomicU64,
        native_objs:
            std::sync::Mutex<std::collections::HashMap<u64, Vec<(u64, amda_elf::KernelMetadata)>>>,
        native_kernels: std::sync::Mutex<std::collections::HashMap<u64, amda_elf::KernelMetadata>>,
        dispatched: std::sync::Mutex<Vec<RecordedDispatch>>,
    }

    impl Track2PacketRecorder {
        fn new(inner: Arc<MockBackend>, start_id: u64) -> Arc<Self> {
            Arc::new(Self {
                inner,
                next_id: std::sync::atomic::AtomicU64::new(start_id),
                native_objs: std::sync::Mutex::new(std::collections::HashMap::new()),
                native_kernels: std::sync::Mutex::new(std::collections::HashMap::new()),
                dispatched: std::sync::Mutex::new(Vec::new()),
            })
        }
    }

    impl amda_hal::DeviceBackend for Track2PacketRecorder {
        fn devices(&self) -> &[amda_hal::DeviceInfo] { self.inner.devices() }
        fn alloc_vram(&self, d: usize, sz: usize, al: usize) -> Result<u64, amda_hal::HalError> { self.inner.alloc_vram(d, sz, al) }
        fn free_vram(&self, d: usize, ptr: u64) -> Result<(), amda_hal::HalError> { self.inner.free_vram(d, ptr) }
        fn register_userptr(&self, d: usize, p: *mut u8, sz: usize) -> Result<u64, amda_hal::HalError> { self.inner.register_userptr(d, p, sz) }
        fn unregister_userptr(&self, d: usize, gp: u64) -> Result<(), amda_hal::HalError> { self.inner.unregister_userptr(d, gp) }
        fn copy_htod(&self, d: usize, dst: u64, src: &[u8]) -> Result<(), amda_hal::HalError> { self.inner.copy_htod(d, dst, src) }
        fn copy_dtoh(&self, d: usize, dst: &mut [u8], src: u64) -> Result<(), amda_hal::HalError> { self.inner.copy_dtoh(d, dst, src) }
        fn copy_dtod(&self, d: usize, dst: u64, src: u64, len: usize) -> Result<(), amda_hal::HalError> { self.inner.copy_dtod(d, dst, src, len) }
        fn create_queue(&self, d: usize, sz: usize) -> Result<amda_hal::QueueId, amda_hal::HalError> { self.inner.create_queue(d, sz) }
        fn destroy_queue(&self, q: amda_hal::QueueId) -> Result<(), amda_hal::HalError> { self.inner.destroy_queue(q) }
        fn create_signal(&self, init: i64) -> Result<amda_hal::SignalId, amda_hal::HalError> { self.inner.create_signal(init) }
        fn destroy_signal(&self, s: amda_hal::SignalId) -> Result<(), amda_hal::HalError> { self.inner.destroy_signal(s) }
        fn signal_load(&self, s: amda_hal::SignalId) -> Result<i64, amda_hal::HalError> { self.inner.signal_load(s) }
        fn signal_store(&self, s: amda_hal::SignalId, v: i64) -> Result<(), amda_hal::HalError> { self.inner.signal_store(s, v) }
        fn signal_wait(&self, s: amda_hal::SignalId, exp: i64) -> Result<(), amda_hal::HalError> { self.inner.signal_wait(s, exp) }
        fn load_code_object(&self, d: usize, hsaco: &[u8]) -> Result<amda_hal::CodeObjectId, amda_hal::HalError> {
            let parsed = amda_elf::parse_hsaco(hsaco).map_err(|e| amda_hal::HalError::InvalidCodeObject(e.to_string()))?;
            if parsed.amda_ir_payload.is_some() {
                return self.inner.load_code_object(d, hsaco);
            }
            let oid = self.next_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut list = Vec::with_capacity(parsed.kernels.len());
            let mut nk = self.native_kernels.lock().unwrap();
            for km in parsed.kernels {
                let kid = self.next_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                nk.insert(kid, km.clone());
                list.push((kid, km));
            }
            self.native_objs.lock().unwrap().insert(oid, list);
            Ok(amda_hal::CodeObjectId(oid))
        }
        fn unload_code_object(&self, obj: amda_hal::CodeObjectId) -> Result<(), amda_hal::HalError> {
            if let Some(list) = self.native_objs.lock().unwrap().remove(&obj.0) {
                let mut nk = self.native_kernels.lock().unwrap();
                for (kid, _) in list { nk.remove(&kid); }
                return Ok(());
            }
            self.inner.unload_code_object(obj)
        }
        fn get_kernel(&self, obj: amda_hal::CodeObjectId, name: &str) -> Result<(amda_hal::KernelHandle, amda_elf::KernelMetadata), amda_hal::HalError> {
            if let Some(list) = self.native_objs.lock().unwrap().get(&obj.0) {
                for (kid, km) in list {
                    if km.name == name { return Ok((amda_hal::KernelHandle(*kid), km.clone())); }
                }
                return Err(amda_hal::HalError::KernelNotFound(name.to_owned()));
            }
            self.inner.get_kernel(obj, name)
        }
        fn submit_aql_packet(&self, q: amda_hal::QueueId, pkt_bytes: &[u8; 64]) -> Result<(), amda_hal::HalError> {
            let (pt, _, _, _) = amda_hal::decode_aql_header(u16::from_le_bytes([pkt_bytes[0], pkt_bytes[1]]));
            if pt == amda_hal::AqlPacketType::KernelDispatch as u8 {
                let pkt = amda_hal::KernelDispatchPacket::from_bytes(pkt_bytes);
                if let Some(km) = self.native_kernels.lock().unwrap().get(&pkt.kernel_object) {
                    let mut ka = vec![0u8; km.kernarg_segment_size as usize];
                    self.inner.copy_dtoh(0, &mut ka, pkt.kernarg_address)?;
                    self.dispatched.lock().unwrap().push((
                        km.name.clone(),
                        [pkt.grid_size_x, pkt.grid_size_y, pkt.grid_size_z],
                        [u32::from(pkt.workgroup_size_x), u32::from(pkt.workgroup_size_y), u32::from(pkt.workgroup_size_z)],
                        pkt.group_segment_size,
                        ka,
                    ));
                    if pkt.completion_signal != 0 {
                        self.signal_store(amda_hal::SignalId(pkt.completion_signal), 0)?;
                    }
                    return Ok(());
                }
            }
            self.inner.submit_aql_packet(q, pkt_bytes)
        }
    }

    #[test]
    fn track2_max_fused_quantize_ncols_8192_and_rejection() {
        let _lock = Q8_1_FUSION_ENV_LOCK.lock().unwrap();
        let _g_w64_on = EnvVarGuard::set("AMDA_ENABLE_W64_Q8_1_FUSION", "1");
        let _g_w64_off = EnvVarGuard::remove("AMDA_DISABLE_W64_Q8_1_FUSION");
        let _g_ncols = EnvVarGuard::remove("AMDA_MAX_FUSED_QUANTIZE_NCOLS");
        let _g_rows = EnvVarGuard::remove("AMDA_MAX_FUSED_QUANTIZE_ROWS");
        let _g_moe = EnvVarGuard::remove("AMDA_DISABLE_MOE_Q8_1_FUSION");

        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx942));
        let rec = Track2PacketRecorder::new(Arc::clone(&mock), 0x9700_0000);
        let rt = Runtime::with_backend(Arc::clone(&rec) as Arc<dyn amda_hal::DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();
        ctx.set_force_mmvq_fastpath(true);

        let quant_name = "_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3";
        let mmvq_name = "_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb1ELb1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePvS0_j5uint3jjjS7_jjjS7_jjjj";
        let ptx = format!(
            ".version 8.0\n.target sm_80\n.address_size 64\n\
             .visible .entry {quant_name}(\n\
               .param .u64 q0, .param .u64 q1, .param .u64 q2, .param .u64 q3,\n\
               .param .u64 q4, .param .u64 q5, .param .u64 q6, .param .u32 q7,\n\
               .param .align 4 .b8 q8[12]\n\
             ) {{ ret; }}\n\
             .visible .entry {mmvq_name}(\n\
               .param .u64 vx, .param .u64 vy, .param .u64 ids,\n\
               .param .align 8 .b8 fus[80], .param .u64 dst, .param .u32 td,\n\
               .param .u32 ncols_x, .param .align 4 .b8 nch[12],\n\
               .param .u32 srx, .param .u32 scy, .param .u32 scd,\n\
               .param .align 4 .b8 cr[12], .param .u32 scx, .param .u32 scyy, .param .u32 scdd,\n\
               .param .align 4 .b8 sr[12], .param .u32 ssx, .param .u32 ssy, .param .u32 ssd,\n\
               .param .u32 isd\n\
             ) {{ ret; }}\n"
        );
        let module = ctx.load_module(ptx.as_bytes()).unwrap();
        let f_quant = module.get_function(quant_name).unwrap();
        let f_mmvq = module.get_function(mmvq_name).unwrap();

        let make_quant_ka = |x: u64, vy: u64, ne00: u64| {
            let mut u3_one = [0u8; 12];
            u3_one[8..12].copy_from_slice(&1u32.to_le_bytes());
            pack_kernargs(
                &f_quant.metadata,
                &[
                    &x.to_le_bytes(),
                    &vy.to_le_bytes(),
                    &ne00.to_le_bytes(),
                    &ne00.to_le_bytes(),
                    &ne00.to_le_bytes(),
                    &ne00.to_le_bytes(),
                    &ne00.to_le_bytes(),
                    &1u32.to_le_bytes(),
                    &u3_one,
                ],
            )
            .unwrap()
        };
        let make_mmvq_ka = |vx: u64, vy: u64, dst: u64, ncols: u32, nrows: u32| {
            let meta = &f_mmvq.metadata;
            let mut ka = vec![0u8; meta.kernarg_segment_size as usize];
            let wr = |b: &mut [u8], i: usize, bytes: &[u8]| {
                let off = meta.args[i].offset as usize;
                b[off..off + bytes.len()].copy_from_slice(bytes);
            };
            wr(&mut ka, 0, &vx.to_le_bytes());
            wr(&mut ka, 1, &vy.to_le_bytes());
            wr(&mut ka, 4, &dst.to_le_bytes());
            wr(&mut ka, 5, &0u32.to_le_bytes());
            wr(&mut ka, 6, &ncols.to_le_bytes());
            let nch_off = meta.args[7].offset as usize + 8;
            ka[nch_off..nch_off + 4].copy_from_slice(&1u32.to_le_bytes());
            wr(&mut ka, 8, &(ncols / 32).to_le_bytes());
            wr(&mut ka, 10, &nrows.to_le_bytes());
            let cr_off = meta.args[11].offset as usize + 8;
            ka[cr_off..cr_off + 4].copy_from_slice(&1u32.to_le_bytes());
            let sr_off = meta.args[15].offset as usize + 8;
            ka[sr_off..sr_off + 4].copy_from_slice(&1u32.to_le_bytes());
            ka
        };
        let build_single = |x: u64, vy: u64, vx: u64, dst: u64, ncols: u32, nrows: u32| {
            let mut g = ExecutionGraph::new();
            let n_q = g
                .add_kernel_node(
                    &f_quant,
                    [ncols / 256, 1, 1],
                    [256, 1, 1],
                    0,
                    make_quant_ka(x, vy, u64::from(ncols)),
                    &[],
                )
                .unwrap();
            g.add_kernel_node(
                &f_mmvq,
                [nrows, 1, 1],
                [32, 4, 1],
                0,
                make_mmvq_ka(vx, vy, dst, ncols, nrows),
                &[n_q],
            )
            .unwrap();
            g
        };

        let x1 = 0x1000_0000u64;
        let x2 = 0x1010_0000u64;
        let vy = 0x1100_0000u64;
        let vx = 0x1200_0000u64;
        let vx2 = 0x1400_0000u64;
        let dst = 0x1600_0000u64;
        let dst2 = 0x1610_0000u64;

        // 1) Default `MAX_FUSED_QUANTIZE_NCOLS = 5120`: `ncols = 8192` is rejected.
        let g_8192 = build_single(x1, vy, vx, dst, 8192, 256);
        let exec_def_8192 = ctx.instantiate_graph_with_fusion(&g_8192, true).unwrap();
        assert_eq!(exec_def_8192.fused_pairs(), 0, "ncols=8192 must reject under default cap 5120");
        assert_eq!(exec_def_8192.step_count(), 2);

        // 2) Env override `AMDA_MAX_FUSED_QUANTIZE_NCOLS=8192` enables `ncols = 8192` fusion
        //    with `9232 B` dynamic LDS, fast in-place update, and rejects `8224`.
        let exec = {
            let _g = EnvVarGuard::set("AMDA_MAX_FUSED_QUANTIZE_NCOLS", "8192");
            let exec = ctx.instantiate_graph_with_fusion(&g_8192, true).unwrap();
            assert_eq!(exec.fused_pairs(), 1, "ncols=8192 must fuse into W64 mmvq under env cap 8192");
            assert_eq!(exec.step_count(), 1);
            ctx.launch_graph(&exec, None).unwrap();
            ctx.synchronize().unwrap();
            {
                let dispatched = rec.dispatched.lock().unwrap();
                assert_eq!(dispatched.len(), 1);
                let (ref name, grid, block, smem, ref ka) = dispatched[0];
                assert_eq!(name, "amda_ggml_mmvq_w64_q8_0");
                assert_eq!(grid, [256 * 64, 1, 1]);
                assert_eq!(block, [64, 1, 1]);
                assert_eq!(smem, 16 + 256 * 36);
                assert_eq!(u64::from_le_bytes(ka[8..16].try_into().unwrap()), x1);
                assert_eq!(u32::from_le_bytes(ka[108..112].try_into().unwrap()), 1);
            }

            // Fast in-place update patches `x_ptr` and keeps `flags == 1` and `9232 B` LDS.
            rec.dispatched.lock().unwrap().clear();
            let g_8192_upd = build_single(x2, vy, vx, dst, 8192, 256);
            assert!(ctx.try_update_graph_in_place(&exec, &g_8192_upd).unwrap());
            ctx.launch_graph(&exec, None).unwrap();
            ctx.synchronize().unwrap();
            {
                let dispatched = rec.dispatched.lock().unwrap();
                assert_eq!(dispatched.len(), 1);
                let (_, _, _, smem, ref ka) = dispatched[0];
                assert_eq!(smem, 16 + 256 * 36);
                assert_eq!(u64::from_le_bytes(ka[8..16].try_into().unwrap()), x2);
                assert_eq!(u32::from_le_bytes(ka[108..112].try_into().unwrap()), 1);
            }

            // `ncols = 8192 + 32` is rejected by env cap `8192`.
            let g_8224 = build_single(x1, vy, vx, dst, 8224, 256);
            let exec_8224 = ctx.instantiate_graph_with_fusion(&g_8224, true).unwrap();
            assert_eq!(exec_8224.fused_pairs(), 0, "ncols=8224 must be rejected at env cap 8192");
            assert_eq!(exec_8224.step_count(), 2);
            exec
        };

        // 3) Back at default `5120`, fast-update rejects the `ncols=8192` fused graph.
        assert!(
            !ctx.try_update_graph_in_place(&exec, &g_8192).unwrap(),
            "fast-update must reject fused ncols=8192 under default cap 5120"
        );

        // 4) QKV2 (`512 + 512 = 1024 <= 1216`) rejects at default `5120`, fuses at env `8192`,
        //    and rejects at `8224`.
        let build_qkv2 = |ncols: u32| {
            let mut g = ExecutionGraph::new();
            let n_q = g
                .add_kernel_node(
                    &f_quant,
                    [ncols / 256, 1, 1],
                    [256, 1, 1],
                    0,
                    make_quant_ka(x1, vy, u64::from(ncols)),
                    &[],
                )
                .unwrap();
            let n_0 = g
                .add_kernel_node(
                    &f_mmvq,
                    [512, 1, 1],
                    [32, 4, 1],
                    0,
                    make_mmvq_ka(vx, vy, dst, ncols, 512),
                    &[n_q],
                )
                .unwrap();
            g.add_kernel_node(
                &f_mmvq,
                [512, 1, 1],
                [32, 4, 1],
                0,
                make_mmvq_ka(vx2, vy, dst2, ncols, 512),
                &[n_0],
            )
            .unwrap();
            g
        };
        let exec_qkv_def = ctx.instantiate_graph_with_fusion(&build_qkv2(8192), true).unwrap();
        assert_eq!(exec_qkv_def.fused_pairs(), 1, "qkv2 must NOT absorb quantize_q8_1 at ncols=8192 under default cap 5120");
        assert_eq!(exec_qkv_def.step_count(), 2);
        {
            let _g = EnvVarGuard::set("AMDA_MAX_FUSED_QUANTIZE_NCOLS", "8192");
            rec.dispatched.lock().unwrap().clear();
            let exec_qkv_ok = ctx.instantiate_graph_with_fusion(&build_qkv2(8192), true).unwrap();
            assert_eq!(exec_qkv_ok.fused_pairs(), 2, "qkv2 must absorb quantize_q8_1 at ncols=8192");
            assert_eq!(exec_qkv_ok.step_count(), 1);
            ctx.launch_graph(&exec_qkv_ok, None).unwrap();
            ctx.synchronize().unwrap();
            {
                let dispatched = rec.dispatched.lock().unwrap();
                assert_eq!(dispatched[0].0, "amda_ggml_mmvq_qkv3_w64_q8_0");
                assert_eq!(dispatched[0].3, 16 + 256 * 36);
                assert_eq!(u64::from_le_bytes(dispatched[0].4[0..8].try_into().unwrap()), x1);
                assert_eq!(u32::from_le_bytes(dispatched[0].4[108..112].try_into().unwrap()), 1);
            }
            let exec_qkv_rej = ctx.instantiate_graph_with_fusion(&build_qkv2(8224), true).unwrap();
            assert_eq!(exec_qkv_rej.fused_pairs(), 1, "qkv2 must NOT absorb quantize_q8_1 at ncols=8224");
            assert_eq!(exec_qkv_rej.step_count(), 2);
        }

        // 5) `nrows = 2048` rejects under default `MAX_FUSED_QUANTIZE_ROWS = 1216`, fuses under env overrides.
        let g_r2048 = build_single(x1, vy, vx, dst, 8192, 2048);
        let exec_r_def = ctx.instantiate_graph_with_fusion(&g_r2048, true).unwrap();
        assert_eq!(exec_r_def.fused_pairs(), 0);
        {
            let _g_n = EnvVarGuard::set("AMDA_MAX_FUSED_QUANTIZE_NCOLS", "8192");
            let _g_r = EnvVarGuard::set("AMDA_MAX_FUSED_QUANTIZE_ROWS", "2048");
            let exec_r_ovr = ctx.instantiate_graph_with_fusion(&g_r2048, true).unwrap();
            assert_eq!(exec_r_ovr.fused_pairs(), 1, "nrows=2048 must fuse with AMDA_MAX_FUSED_QUANTIZE_ROWS=2048");
            assert_eq!(exec_r_ovr.step_count(), 1);
        }

        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn track2_moe_quantize_q8_1_mmvq_fusion_and_guards() {
        let _lock = Q8_1_FUSION_ENV_LOCK.lock().unwrap();
        let _g_w64_on = EnvVarGuard::set("AMDA_ENABLE_W64_Q8_1_FUSION", "1");
        let _g_w64_off = EnvVarGuard::remove("AMDA_DISABLE_W64_Q8_1_FUSION");
        let _g_ncols = EnvVarGuard::remove("AMDA_MAX_FUSED_QUANTIZE_NCOLS");
        let _g_rows = EnvVarGuard::remove("AMDA_MAX_FUSED_QUANTIZE_ROWS");
        let _g_moe = EnvVarGuard::remove("AMDA_DISABLE_MOE_Q8_1_FUSION");

        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx942));
        let rec = Track2PacketRecorder::new(Arc::clone(&mock), 0x9800_0000);
        let rt = Runtime::with_backend(Arc::clone(&rec) as Arc<dyn amda_hal::DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();
        ctx.set_force_mmvq_fastpath(true);

        let quant_name = "_Z13quantize_q8_1IfEvPKT_Pvlllllj5uint3";
        let mmvq_name = "_Z13mul_mat_vec_qIL9ggml_type2ELi1ELb1ELb1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePvS0_j5uint3jjjS7_jjjS7_jjjj";
        let ptx = format!(
            ".version 8.0\n.target sm_80\n.address_size 64\n\
             .visible .entry {quant_name}(\n\
               .param .u64 q0, .param .u64 q1, .param .u64 q2, .param .u64 q3,\n\
               .param .u64 q4, .param .u64 q5, .param .u64 q6, .param .u32 q7,\n\
               .param .align 4 .b8 q8[12]\n\
             ) {{ ret; }}\n\
             .visible .entry {mmvq_name}(\n\
               .param .u64 vx, .param .u64 vy, .param .u64 ids,\n\
               .param .align 8 .b8 fus[80], .param .u64 dst, .param .u32 td,\n\
               .param .u32 ncols_x, .param .align 4 .b8 nch[12],\n\
               .param .u32 srx, .param .u32 scy, .param .u32 scd,\n\
               .param .align 4 .b8 cr[12], .param .u32 scx, .param .u32 scyy, .param .u32 scdd,\n\
               .param .align 4 .b8 sr[12], .param .u32 ssx, .param .u32 ssy, .param .u32 ssd,\n\
               .param .u32 isd\n\
             ) {{ ret; }}\n"
        );
        let module = ctx.load_module(ptx.as_bytes()).unwrap();
        let f_quant = module.get_function(quant_name).unwrap();
        let f_mmvq = module.get_function(mmvq_name).unwrap();

        let make_quant_ka = |x: u64, vy: u64, ne00: u64| {
            let mut u3_one = [0u8; 12];
            u3_one[8..12].copy_from_slice(&1u32.to_le_bytes());
            pack_kernargs(
                &f_quant.metadata,
                &[
                    &x.to_le_bytes(),
                    &vy.to_le_bytes(),
                    &ne00.to_le_bytes(),
                    &ne00.to_le_bytes(),
                    &ne00.to_le_bytes(),
                    &ne00.to_le_bytes(),
                    &ne00.to_le_bytes(),
                    &1u32.to_le_bytes(),
                    &u3_one,
                ],
            )
            .unwrap()
        };
        let make_moe_ka = |vx: u64, vy: u64, ids: u64, dst: u64, ncols: u32, nrows: u32, nch_y: u32| {
            let meta = &f_mmvq.metadata;
            let mut ka = vec![0u8; meta.kernarg_segment_size as usize];
            let wr = |b: &mut [u8], i: usize, bytes: &[u8]| {
                let off = meta.args[i].offset as usize;
                b[off..off + bytes.len()].copy_from_slice(bytes);
            };
            wr(&mut ka, 0, &vx.to_le_bytes());
            wr(&mut ka, 1, &vy.to_le_bytes());
            wr(&mut ka, 2, &ids.to_le_bytes());
            wr(&mut ka, 4, &dst.to_le_bytes());
            wr(&mut ka, 5, &0u32.to_le_bytes());
            wr(&mut ka, 6, &ncols.to_le_bytes());
            let nch_off = meta.args[7].offset as usize + 8;
            ka[nch_off..nch_off + 4].copy_from_slice(&nch_y.to_le_bytes());
            wr(&mut ka, 8, &(ncols / 32).to_le_bytes());
            wr(&mut ka, 10, &nrows.to_le_bytes());
            let cr_off = meta.args[11].offset as usize + 8;
            ka[cr_off..cr_off + 4].copy_from_slice(&1u32.to_le_bytes());
            wr(&mut ka, 14, &nrows.to_le_bytes()); // stride_channel_dst
            let sr_off = meta.args[15].offset as usize + 8;
            ka[sr_off..sr_off + 4].copy_from_slice(&1u32.to_le_bytes());
            ka
        };
        let build_moe = |x: u64, vy: u64, vx: u64, ids: u64, dst: u64, ncols: u32, nrows: u32, nch_y: u32| {
            let mut g = ExecutionGraph::new();
            let n_q = g
                .add_kernel_node(
                    &f_quant,
                    [ncols / 256, 1, 1],
                    [256, 1, 1],
                    0,
                    make_quant_ka(x, vy, u64::from(ncols)),
                    &[],
                )
                .unwrap();
            g.add_kernel_node(
                &f_mmvq,
                [nrows, 8, 1],
                [32, 4, 1],
                0,
                make_moe_ka(vx, vy, ids, dst, ncols, nrows, nch_y),
                &[n_q],
            )
            .unwrap();
            g
        };

        let x1 = 0x2000_0000u64;
        let x2 = 0x2010_0000u64;
        let vy = 0x2100_0000u64;
        let vx = 0x2200_0000u64;
        let ids = 0x2300_0000u64;
        let dst = 0x2400_0000u64;

        // 1) W64 MoE (`nrows=256, ids!=NULL, nchannels_y=1`) fuses cleanly and keeps `grid=[256,8,1]`.
        let g_moe = build_moe(x1, vy, vx, ids, dst, 2048, 256, 1);
        let exec = ctx.instantiate_graph_with_fusion(&g_moe, true).unwrap();
        assert_eq!(exec.fused_pairs(), 1, "W64 MoE (nchannels_y=1) must fuse with quantize_q8_1");
        assert_eq!(exec.step_count(), 1);
        ctx.launch_graph(&exec, None).unwrap();
        ctx.synchronize().unwrap();
        {
            let dispatched = rec.dispatched.lock().unwrap();
            assert_eq!(dispatched.len(), 1);
            let (ref name, grid, block, smem, ref ka) = dispatched[0];
            assert_eq!(name, "amda_ggml_mmvq_w64_q4_0");
            assert_eq!(grid, [256 * 64, 8, 1]);
            assert_eq!(block, [64, 1, 1]);
            assert_eq!(smem, 16 + 64 * 36);
            assert_eq!(u64::from_le_bytes(ka[8..16].try_into().unwrap()), x1);
            assert_eq!(u32::from_le_bytes(ka[108..112].try_into().unwrap()), 1);
            assert_eq!(u64::from_le_bytes(ka[112..120].try_into().unwrap()), ids);
        }

        // 2) Fast in-place update patches `x_ptr` cleanly on fused MoE node.
        rec.dispatched.lock().unwrap().clear();
        let g_moe_upd = build_moe(x2, vy, vx, ids, dst, 2048, 256, 1);
        assert!(ctx.try_update_graph_in_place(&exec, &g_moe_upd).unwrap());
        ctx.launch_graph(&exec, None).unwrap();
        ctx.synchronize().unwrap();
        {
            let dispatched = rec.dispatched.lock().unwrap();
            assert_eq!(u64::from_le_bytes(dispatched[0].4[8..16].try_into().unwrap()), x2);
            assert_eq!(u32::from_le_bytes(dispatched[0].4[108..112].try_into().unwrap()), 1);
        }

        // 3) Kill-switch `AMDA_DISABLE_MOE_Q8_1_FUSION=1` disables MoE fusion and rejects fast-update.
        {
            let _g = EnvVarGuard::set("AMDA_DISABLE_MOE_Q8_1_FUSION", "1");
            assert!(!ctx.try_update_graph_in_place(&exec, &g_moe).unwrap());
            let exec_off = ctx.instantiate_graph_with_fusion(&g_moe, true).unwrap();
            assert_eq!(exec_off.fused_pairs(), 0);
            assert_eq!(exec_off.step_count(), 2);
        }

        // 4) `nchannels_y = 8` MUST be rejected (`flags=1` uses 36 B Q8_1 stride, not F32 stride).
        let exec_nch = ctx
            .instantiate_graph_with_fusion(&build_moe(x1, vy, vx, ids, dst, 2048, 256, 8), true)
            .unwrap();
        assert_eq!(exec_nch.fused_pairs(), 0, "MoE nchannels_y>1 must NOT fuse");
        assert_eq!(exec_nch.step_count(), 2);

        // 5) `nrows = 512` selects W256 (no `flags=1` LDS quantize stage) -> MUST be rejected.
        let exec_w256 = ctx
            .instantiate_graph_with_fusion(&build_moe(x1, vy, vx, ids, dst, 2048, 512, 1), true)
            .unwrap();
        assert_eq!(exec_w256.fused_pairs(), 0, "W256 MoE must NOT fuse");
        assert_eq!(exec_w256.step_count(), 2);

        // 6) `x_ptr` aliasing `ids` or `dst` -> MUST be rejected.
        let exec_alias_ids = ctx
            .instantiate_graph_with_fusion(&build_moe(ids, vy, vx, ids, dst, 2048, 256, 1), true)
            .unwrap();
        assert_eq!(exec_alias_ids.fused_pairs(), 0, "x_ptr aliasing ids_ptr must NOT fuse");
        let exec_alias_dst = ctx
            .instantiate_graph_with_fusion(&build_moe(dst + 4096, vy, vx, ids, dst, 2048, 256, 1), true)
            .unwrap();
        assert_eq!(exec_alias_dst.fused_pairs(), 0, "x_ptr aliasing multi-expert dst must NOT fuse");

        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn pp512_rms_norm_2d_and_unary_gated_mmq_d4_live_signatures_intercept() {
        let _env_lock = Q8_1_FUSION_ENV_LOCK.lock().unwrap();
        let _g_en = EnvVarGuard::remove("AMDA_DISABLE_RMS_NORM_2D");
        let _g_ug = EnvVarGuard::remove("AMDA_DISABLE_UNARY_GATED_MMQ_D4");
        let _g_hyb = EnvVarGuard::remove("AMDA_DISABLE_HYBRID_NATIVE");

        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx942));
        let rec = Track2PacketRecorder::new(Arc::clone(&mock), 0xB400_0000);
        let rt = Runtime::with_backend(Arc::clone(&rec) as Arc<dyn amda_hal::DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();
        ctx.set_force_mmvq_fastpath(true);

        let table = ctx.mmvq_native_table().expect("v27 native table loads");
        assert!(table.rms_norm_f32_w64.is_some(), "v27 AOT must include rms_norm_f32_w64");
        assert!(
            table.unary_gated_mmq_d4.is_some(),
            "v27 AOT must include unary_gated_mmq_q8_1_d4"
        );

        let rms_1 = "_Z12rms_norm_f32IfLi512ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f";
        let rms_2 = "_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f";
        let rms_3 = "_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f";
        let ug_sym = "_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_6862213c_8_unary_cu_eb6d53667op_siluEfEEfEvPKT0_S3_PS1_llll";
        let qmmq_sym = "_Z17quantize_mmq_q8_1IfL18mmq_q8_1_ds_layout0ELb0EEvPKT_PKiPvllllliii";

        let rms_params = "(
               .param .u64 p0, .param .u64 p1, .param .u32 p2, .param .u32 p3, .param .u32 p4,
               .param .u64 p5, .param .u64 p6, .param .u64 p7, .param .f32 p8,
               .param .u64 p9, .param .u64 p10, .param .u64 p11, .param .u64 p12,
               .param .align 4 .b8 p13[12], .param .align 4 .b8 p14[12], .param .align 4 .b8 p15[12], .param .align 4 .b8 p16[12],
               .param .u64 p17, .param .u64 p18, .param .u64 p19, .param .u64 p20,
               .param .align 4 .b8 p21[12], .param .align 4 .b8 p22[12], .param .align 4 .b8 p23[12], .param .align 4 .b8 p24[12],
               .param .f32 p25
             ) { ret; }";
        let ptx = format!(
            ".version 8.0\n.target sm_80\n.address_size 64\n\
             .visible .entry {rms_1}{rms_params}\n\
             .visible .entry {rms_2}{rms_params}\n\
             .visible .entry {rms_3}{rms_params}\n\
             .visible .entry {ug_sym}(\n\
               .param .u64 u0, .param .u64 u1, .param .u64 u2,\n\
               .param .u64 u3, .param .u64 u4, .param .u64 u5, .param .u64 u6\n\
             ) {{ ret; }}\n\
             .visible .entry {qmmq_sym}(\n\
               .param .u64 q0, .param .u64 q1, .param .u64 q2, .param .u64 q3,\n\
               .param .u64 q4, .param .u64 q5, .param .u64 q6, .param .u64 q7,\n\
               .param .u32 q8, .param .u32 q9, .param .u32 q10\n\
             ) {{ ret; }}\n"
        );
        let module = ctx.load_module(ptx.as_bytes()).unwrap();
        let f_rms1 = module.get_function(rms_1).unwrap();
        let f_rms2 = module.get_function(rms_2).unwrap();
        let f_rms3 = module.get_function(rms_3).unwrap();
        let f_ug = module.get_function(ug_sym).unwrap();
        let f_qmmq = module.get_function(qmmq_sym).unwrap();

        let write_field = |buf: &mut [u8], meta: &amda_elf::KernelMetadata, idx: usize, bytes: &[u8]| {
            let off = meta.args[idx].offset as usize;
            buf[off..off + bytes.len()].copy_from_slice(bytes);
        };
        let make_rms_ka = |meta: &amda_elf::KernelMetadata,
                           x: u64,
                           dst: u64,
                           mul: u64,
                           ncols: u32,
                           nrows: u32,
                           nch: u32,
                           scale_out: f32| {
            let mut ka = vec![0u8; meta.kernarg_segment_size as usize];
            write_field(&mut ka, meta, 0, &x.to_le_bytes());
            write_field(&mut ka, meta, 1, &dst.to_le_bytes());
            write_field(&mut ka, meta, 2, &ncols.to_le_bytes());
            write_field(&mut ka, meta, 3, &nch.to_le_bytes());
            write_field(&mut ka, meta, 4, &1u32.to_le_bytes());
            write_field(&mut ka, meta, 5, &u64::from(ncols).to_le_bytes());
            write_field(&mut ka, meta, 6, &(u64::from(nrows) * u64::from(ncols)).to_le_bytes());
            write_field(&mut ka, meta, 8, &1e-6_f32.to_le_bytes());
            write_field(&mut ka, meta, 9, &mul.to_le_bytes());
            write_field(&mut ka, meta, 10, &u64::from(ncols).to_le_bytes());
            write_field(&mut ka, meta, 11, &0u64.to_le_bytes());
            let m_nc = meta.args[13].offset as usize + 8;
            ka[m_nc..m_nc + 4].copy_from_slice(&ncols.to_le_bytes());
            let m_nr = meta.args[14].offset as usize + 8;
            ka[m_nr..m_nr + 4].copy_from_slice(&1u32.to_le_bytes());
            let m_nch = meta.args[15].offset as usize + 8;
            ka[m_nch..m_nch + 4].copy_from_slice(&1u32.to_le_bytes());
            let m_ns = meta.args[16].offset as usize + 8;
            ka[m_ns..m_ns + 4].copy_from_slice(&1u32.to_le_bytes());
            write_field(&mut ka, meta, 25, &scale_out.to_le_bytes());
            ka
        };

        let x = 0x1_0000_0000u64;
        let dst = 0x2_0000_0000u64;
        let mul = 0x3_0000_0000u64;

        // 1) All 3 live 2D `pp512` `rms_norm_f32` launches intercept by default.
        let mut g_rms = ExecutionGraph::new();
        let n1 = g_rms
            .add_kernel_node(
                &f_rms1,
                [4, 512, 1],
                [512, 1, 1],
                0,
                make_rms_ka(&f_rms1.metadata, x, dst, mul, 2048, 4, 512, 1.0),
                &[],
            )
            .unwrap();
        let n2 = g_rms
            .add_kernel_node(
                &f_rms2,
                [8, 512, 1],
                [64, 1, 1],
                0,
                make_rms_ka(&f_rms2.metadata, x, dst, 0, 128, 8, 512, 0.25),
                &[n1],
            )
            .unwrap();
        let _n3 = g_rms
            .add_kernel_node(
                &f_rms3,
                [16, 512, 1],
                [64, 1, 1],
                0,
                make_rms_ka(&f_rms3.metadata, x, dst, mul, 128, 16, 512, 1.0),
                &[n2],
            )
            .unwrap();
        let exec_rms = ctx.instantiate_graph_with_fusion(&g_rms, true).unwrap();
        ctx.launch_graph(&exec_rms, None).unwrap();
        ctx.synchronize().unwrap();
        {
            let dispatched = rec.dispatched.lock().unwrap();
            assert_eq!(dispatched.len(), 3);
            for (name, _, _, _, _) in dispatched.iter() {
                assert_eq!(name, amda_compiler::GGML_RMS_NORM_F32_W64_KERNEL_NAME);
            }
            // AQL packets encode `grid_size = grid_dim * block_dim` (wave64 => 64 threads/WG).
            assert_eq!(dispatched[0].1, [4 * 64, 512, 1]);
            assert_eq!(dispatched[0].2, [64, 1, 1]);
            assert_eq!(dispatched[1].1, [4 * 64, 512, 1]); // Wave64 pair_mode halves 8 -> 4
            assert_eq!(dispatched[1].2, [64, 1, 1]);
            assert_eq!(f32::from_le_bytes(dispatched[1].4[100..104].try_into().unwrap()), 0.25);
            assert_eq!(dispatched[2].1, [8 * 64, 512, 1]); // Wave64 pair_mode halves 16 -> 8
            assert_eq!(dispatched[2].2, [64, 1, 1]);
        }

        // 2) 1D `grid_dim = [4, 1, 1]` intercepts by default (`v34` win) and falls back under `AMDA_RMS_NORM_BX4=0`.
        rec.dispatched.lock().unwrap().clear();
        let mut g_1d = ExecutionGraph::new();
        g_1d.add_kernel_node(
            &f_rms1,
            [4, 1, 1],
            [512, 1, 1],
            0,
            make_rms_ka(&f_rms1.metadata, x, dst, mul, 2048, 4, 1, 1.0),
            &[],
        )
        .unwrap();
        let exec_1d = ctx.instantiate_graph_with_fusion(&g_1d, true).unwrap();
        ctx.launch_graph(&exec_1d, None).unwrap();
        ctx.synchronize().unwrap();
        {
            let dispatched = rec.dispatched.lock().unwrap();
            assert_eq!(dispatched.len(), 1);
            assert_eq!(
                dispatched[0].0,
                amda_compiler::GGML_RMS_NORM_F32_W64_KERNEL_NAME
            );
        }
        {
            let _g = EnvVarGuard::set("AMDA_RMS_NORM_BX4", "0");
            rec.dispatched.lock().unwrap().clear();
            let exec_1d_off = ctx.instantiate_graph_with_fusion(&g_1d, true).unwrap();
            ctx.launch_graph(&exec_1d_off, None).unwrap();
            ctx.synchronize().unwrap();
            let dispatched = rec.dispatched.lock().unwrap();
            assert!(
                dispatched.is_empty(),
                "AMDA_RMS_NORM_BX4=0 must force 1D rms_norm_f32 back to PTX"
            );
        }

        // 3) Kill-switch `AMDA_DISABLE_RMS_NORM_2D=1` disables 2D interception cleanly.
        {
            let _g = EnvVarGuard::set("AMDA_DISABLE_RMS_NORM_2D", "1");
            rec.dispatched.lock().unwrap().clear();
            let exec_off = ctx.instantiate_graph_with_fusion(&g_rms, true).unwrap();
            ctx.launch_graph(&exec_off, None).unwrap();
            ctx.synchronize().unwrap();
            let dispatched = rec.dispatched.lock().unwrap();
            assert!(dispatched
                .iter()
                .all(|d| d.0 != amda_compiler::GGML_RMS_NORM_F32_W64_KERNEL_NAME));
        }

        // 4) Live `pp512` `unary_gated_op_kernel` (`grid=[1024,1,1]`) + `quantize_mmq_q8_1_d4`
        // (`grid=[4096,1,1]`) fuses for exact-row (`n=512`), strided fused gate+up (`o0=o1=1024`),
        // and flattened contiguous (`n=4096` and `n=2_097_152`) shapes, eliding dead F32 temp.
        let gate = 0x4_0000_0000u64;
        let up = 0x4_0400_0000u64;
        let ug_dst = 0x4_0800_0000u64;
        let vy = 0x4_0C00_0000u64;
        let total = 512u64 * 4096u64;
        let cases = [
            (512u64, 512u64, 512u64),
            (512u64, 1024u64, 1024u64),
            (4096u64, 4096u64, 4096u64),
            (total, total, total),
        ];
        for (n, o0, o1) in cases {
            rec.dispatched.lock().unwrap().clear();
            let mut ka_ug = vec![0u8; f_ug.metadata.kernarg_segment_size as usize];
            write_field(&mut ka_ug, &f_ug.metadata, 0, &gate.to_le_bytes());
            write_field(&mut ka_ug, &f_ug.metadata, 1, &up.to_le_bytes());
            write_field(&mut ka_ug, &f_ug.metadata, 2, &ug_dst.to_le_bytes());
            write_field(&mut ka_ug, &f_ug.metadata, 3, &total.to_le_bytes());
            write_field(&mut ka_ug, &f_ug.metadata, 4, &n.to_le_bytes());
            write_field(&mut ka_ug, &f_ug.metadata, 5, &o0.to_le_bytes());
            write_field(&mut ka_ug, &f_ug.metadata, 6, &o1.to_le_bytes());

            let mut ka_q = vec![0u8; f_qmmq.metadata.kernarg_segment_size as usize];
            write_field(&mut ka_q, &f_qmmq.metadata, 0, &ug_dst.to_le_bytes());
            write_field(&mut ka_q, &f_qmmq.metadata, 1, &0u64.to_le_bytes());
            write_field(&mut ka_q, &f_qmmq.metadata, 2, &vy.to_le_bytes());
            write_field(&mut ka_q, &f_qmmq.metadata, 3, &512u64.to_le_bytes());
            write_field(&mut ka_q, &f_qmmq.metadata, 4, &512u64.to_le_bytes());
            write_field(&mut ka_q, &f_qmmq.metadata, 5, &total.to_le_bytes());
            write_field(&mut ka_q, &f_qmmq.metadata, 6, &0u64.to_le_bytes());
            write_field(&mut ka_q, &f_qmmq.metadata, 7, &512u64.to_le_bytes());
            write_field(&mut ka_q, &f_qmmq.metadata, 8, &4096u32.to_le_bytes());
            write_field(&mut ka_q, &f_qmmq.metadata, 9, &1u32.to_le_bytes());
            write_field(&mut ka_q, &f_qmmq.metadata, 10, &0u32.to_le_bytes());

            let mut g_ug = ExecutionGraph::new();
            let nu = g_ug
                .add_kernel_node(&f_ug, [1024, 1, 1], [256, 1, 1], 0, ka_ug, &[])
                .unwrap();
            let _nq = g_ug
                .add_kernel_node(&f_qmmq, [4096, 1, 1], [128, 1, 1], 0, ka_q, &[nu])
                .unwrap();
            let exec_ug = ctx.instantiate_graph_with_fusion(&g_ug, true).unwrap();
            assert_eq!(exec_ug.fused_pairs(), 1, "failed to fuse for n={n}, o0={o0}, o1={o1}");
            assert_eq!(exec_ug.step_count(), 1);
            ctx.launch_graph(&exec_ug, None).unwrap();
            ctx.synchronize().unwrap();
            let dispatched = rec.dispatched.lock().unwrap();
            assert_eq!(dispatched.len(), 1);
            assert_eq!(dispatched[0].0, amda_compiler::GGML_UNARY_GATED_MMQ_D4_KERNEL_NAME);
            // AQL `grid_size_x = 4096 * 128 = 524_288`.
            assert_eq!(dispatched[0].1, [4096 * 128, 1, 1]);
            assert_eq!(dispatched[0].2, [128, 1, 1]);
            assert_eq!(
                u64::from_le_bytes(dispatched[0].4[16..24].try_into().unwrap()),
                0,
                "dead F32 dst store must be elided"
            );
            let exp_o = if n == 512 { o0 as u32 } else { 512u32 };
            assert_eq!(u32::from_le_bytes(dispatched[0].4[40..44].try_into().unwrap()), exp_o);
            assert_eq!(u32::from_le_bytes(dispatched[0].4[44..48].try_into().unwrap()), exp_o);
        }

        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn pp512_rms_norm_2d_edge_strides_eager_and_rejection_guards() {
        let _env_lock = Q8_1_FUSION_ENV_LOCK.lock().unwrap();
        let _g_en = EnvVarGuard::remove("AMDA_DISABLE_RMS_NORM_2D");
        let _g_hyb = EnvVarGuard::remove("AMDA_DISABLE_HYBRID_NATIVE");
        let _g_tr = EnvVarGuard::remove("AMDA_TRACE_RMSNORM");
        let _g_tf = EnvVarGuard::remove("AMDA_TRACE_FUSION");

        let mock = Arc::new(MockBackend::with_isa(IsaTarget::Gfx942));
        let rec = Track2PacketRecorder::new(Arc::clone(&mock), 0xB500_0000);
        let rt = Runtime::with_backend(Arc::clone(&rec) as Arc<dyn amda_hal::DeviceBackend>);
        let ctx = rt.create_context(0).unwrap();
        ctx.set_force_mmvq_fastpath(true);

        let rms_mul = "_Z12rms_norm_f32IfLi512ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f";
        let rms_scale = "_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f";
        let rms_add_scale = "_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb1ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f";
        let rms_params = "(
               .param .u64 p0, .param .u64 p1, .param .u32 p2, .param .u32 p3, .param .u32 p4,
               .param .u64 p5, .param .u64 p6, .param .u64 p7, .param .f32 p8,
               .param .u64 p9, .param .u64 p10, .param .u64 p11, .param .u64 p12,
               .param .align 4 .b8 p13[12], .param .align 4 .b8 p14[12], .param .align 4 .b8 p15[12], .param .align 4 .b8 p16[12],
               .param .u64 p17, .param .u64 p18, .param .u64 p19, .param .u64 p20,
               .param .align 4 .b8 p21[12], .param .align 4 .b8 p22[12], .param .align 4 .b8 p23[12], .param .align 4 .b8 p24[12],
               .param .f32 p25
             ) { ret; }";
        let ptx = format!(
            ".version 8.0\n.target sm_80\n.address_size 64\n\
             .visible .entry {rms_mul}{rms_params}\n\
             .visible .entry {rms_scale}{rms_params}\n\
             .visible .entry {rms_add_scale}{rms_params}\n"
        );
        let module = ctx.load_module(ptx.as_bytes()).unwrap();
        let f_mul = module.get_function(rms_mul).unwrap();
        let f_scale = module.get_function(rms_scale).unwrap();
        let f_add_scale = module.get_function(rms_add_scale).unwrap();

        let write_field = |buf: &mut [u8], meta: &amda_elf::KernelMetadata, idx: usize, bytes: &[u8]| {
            let off = meta.args[idx].offset as usize;
            buf[off..off + bytes.len()].copy_from_slice(bytes);
        };
        #[allow(clippy::too_many_arguments)]
        let make_ka = |meta: &amda_elf::KernelMetadata,
                       x: u64,
                       dst: u64,
                       ncols: u32,
                       nch: u32,
                       ns: u32,
                       sr: i64,
                       sc: i64,
                       mul: u64,
                       m_sr: i64,
                       m_sc: i64,
                       m_dims: [u32; 4],
                       add: u64,
                       a_sr: i64,
                       a_sc: i64,
                       a_dims: [u32; 4],
                       scale_out: f32| {
            let mut ka = vec![0u8; meta.kernarg_segment_size as usize];
            write_field(&mut ka, meta, 0, &x.to_le_bytes());
            write_field(&mut ka, meta, 1, &dst.to_le_bytes());
            write_field(&mut ka, meta, 2, &ncols.to_le_bytes());
            write_field(&mut ka, meta, 3, &nch.to_le_bytes());
            write_field(&mut ka, meta, 4, &ns.to_le_bytes());
            write_field(&mut ka, meta, 5, &(sr as u64).to_le_bytes());
            write_field(&mut ka, meta, 6, &(sc as u64).to_le_bytes());
            write_field(&mut ka, meta, 8, &1e-6_f32.to_le_bytes());
            write_field(&mut ka, meta, 9, &mul.to_le_bytes());
            write_field(&mut ka, meta, 10, &(m_sr as u64).to_le_bytes());
            write_field(&mut ka, meta, 11, &(m_sc as u64).to_le_bytes());
            for (i, d) in m_dims.iter().enumerate() {
                let off = meta.args[13 + i].offset as usize + 8;
                ka[off..off + 4].copy_from_slice(&d.to_le_bytes());
            }
            write_field(&mut ka, meta, 17, &add.to_le_bytes());
            write_field(&mut ka, meta, 18, &(a_sr as u64).to_le_bytes());
            write_field(&mut ka, meta, 19, &(a_sc as u64).to_le_bytes());
            for (i, d) in a_dims.iter().enumerate() {
                let off = meta.args[21 + i].offset as usize + 8;
                ka[off..off + 4].copy_from_slice(&d.to_le_bytes());
            }
            write_field(&mut ka, meta, 25, &scale_out.to_le_bytes());
            ka
        };
        let run_one = |func: &KernelFunction, grid: [u32; 3], block: [u32; 3], ka: Vec<u8>| {
            rec.dispatched.lock().unwrap().clear();
            let mut g = ExecutionGraph::new();
            g.add_kernel_node(func, grid, block, 0, ka, &[]).unwrap();
            let exec = ctx.instantiate_graph_with_fusion(&g, true).unwrap();
            ctx.launch_graph(&exec, None).unwrap();
            ctx.synchronize().unwrap();
            rec.dispatched.lock().unwrap().clone()
        };

        let x = 0x1_0000_0000u64;
        let dst = 0x2_0000_0000u64;
        let mul = 0x3_0000_0000u64;
        let add = 0x4_0000_0000u64;

        // [4,512,1]/[512,1,1] do_mul=1, do_add=0, do_scale=0:
        // a) non-trivial x strides + sliced/larger mul view (m_nc>ncols, m_nr>nrows, m_nch>nch, m_ns>1).
        let d = run_one(
            &f_mul,
            [4, 512, 1],
            [512, 1, 1],
            make_ka(
                &f_mul.metadata, x, dst, 2048, 512, 1, 2560, 16384,
                mul, 4096, 32768, [4096, 8, 1024, 2],
                0, 0, 0, [1, 1, 1, 1], 1.0,
            ),
        );
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].0, amda_compiler::GGML_RMS_NORM_F32_W64_KERNEL_NAME);
        assert_eq!(d[0].1, [4 * 64, 512, 1]);
        assert_eq!(i64::from_le_bytes(d[0].4[32..40].try_into().unwrap()), 2560);
        assert_eq!(i64::from_le_bytes(d[0].4[40..48].try_into().unwrap()), 16384);
        assert_eq!(i64::from_le_bytes(d[0].4[48..56].try_into().unwrap()), 4096);
        assert_eq!(i64::from_le_bytes(d[0].4[56..64].try_into().unwrap()), 32768);
        assert_eq!(u32::from_le_bytes(d[0].4[104..108].try_into().unwrap()), 0);

        // b) broadcast x (stride_row == 0) accepted when dst != x.
        let d = run_one(
            &f_mul,
            [4, 512, 1],
            [512, 1, 1],
            make_ka(
                &f_mul.metadata, x, dst, 2048, 512, 1, 0, 4096,
                mul, -1, -1, [2048, 1, 1, 1],
                0, 0, 0, [1, 1, 1, 1], 1.0,
            ),
        );
        assert_eq!(d.len(), 1);
        assert_eq!(i64::from_le_bytes(d[0].4[32..40].try_into().unwrap()), 0);
        assert_eq!(i64::from_le_bytes(d[0].4[48..56].try_into().unwrap()), 0);

        // c) exact in-place accepted; non-contiguous in-place rejected.
        let d = run_one(
            &f_mul,
            [4, 512, 1],
            [512, 1, 1],
            make_ka(
                &f_mul.metadata, x, x, 2048, 512, 1, 2048, 8192,
                mul, 0, 0, [2048, 1, 1, 1],
                0, 0, 0, [1, 1, 1, 1], 1.0,
            ),
        );
        assert_eq!(d.len(), 1);
        let d = run_one(
            &f_mul,
            [4, 512, 1],
            [512, 1, 1],
            make_ka(
                &f_mul.metadata, x, x, 2048, 512, 1, 2560, 16384,
                mul, 0, 0, [2048, 1, 1, 1],
                0, 0, 0, [1, 1, 1, 1], 1.0,
            ),
        );
        assert!(d.is_empty(), "non-contiguous in-place must reject");

        // d) wrapping mul modulo (m_nr=2 for nrows=4) and mul overlapping dst rejected.
        let d = run_one(
            &f_mul,
            [4, 512, 1],
            [512, 1, 1],
            make_ka(
                &f_mul.metadata, x, dst, 2048, 512, 1, 2048, 8192,
                mul, 2048, 0, [2048, 2, 1, 1],
                0, 0, 0, [1, 1, 1, 1], 1.0,
            ),
        );
        assert!(d.is_empty(), "wrapping mul modulo must reject");
        let d = run_one(
            &f_mul,
            [4, 512, 1],
            [512, 1, 1],
            make_ka(
                &f_mul.metadata, x, dst, 2048, 512, 1, 2048, 8192,
                dst + 4096, 0, 0, [2048, 1, 1, 1],
                0, 0, 0, [1, 1, 1, 1], 1.0,
            ),
        );
        assert!(d.is_empty(), "mul overlapping dst must reject");

        // [8,512,1]/[64,1,1] do_mul=0, do_add=0, do_scale=1 (pair_mode halves 8 -> 4):
        // a) non-trivial Q/K strided x view (sc=4096) with scale_out=0.25.
        let d = run_one(
            &f_scale,
            [8, 512, 1],
            [64, 1, 1],
            make_ka(
                &f_scale.metadata, x, dst, 128, 512, 1, 128, 4096,
                0, 0, 0, [1, 1, 1, 1],
                0, 0, 0, [1, 1, 1, 1], 0.25,
            ),
        );
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].0, amda_compiler::GGML_RMS_NORM_F32_W64_KERNEL_NAME);
        assert_eq!(d[0].1, [4 * 64, 512, 1]);
        assert_eq!(i64::from_le_bytes(d[0].4[40..48].try_into().unwrap()), 4096);
        assert_eq!(f32::from_le_bytes(d[0].4[100..104].try_into().unwrap()), 0.25);
        assert_eq!(u32::from_le_bytes(d[0].4[104..108].try_into().unwrap()), 1);

        // b) exact in-place accepted; non-contiguous in-place and partial overlap rejected.
        let d = run_one(
            &f_scale,
            [8, 512, 1],
            [64, 1, 1],
            make_ka(
                &f_scale.metadata, x, x, 128, 512, 1, 128, 1024,
                0, 0, 0, [1, 1, 1, 1],
                0, 0, 0, [1, 1, 1, 1], 0.25,
            ),
        );
        assert_eq!(d.len(), 1);
        let d = run_one(
            &f_scale,
            [8, 512, 1],
            [64, 1, 1],
            make_ka(
                &f_scale.metadata, x, x, 128, 512, 1, 128, 4096,
                0, 0, 0, [1, 1, 1, 1],
                0, 0, 0, [1, 1, 1, 1], 0.25,
            ),
        );
        assert!(d.is_empty(), "non-contiguous in-place scale norm must reject");
        let d = run_one(
            &f_scale,
            [8, 512, 1],
            [64, 1, 1],
            make_ka(
                &f_scale.metadata, x, x + 4096, 128, 512, 1, 128, 1024,
                0, 0, 0, [1, 1, 1, 1],
                0, 0, 0, [1, 1, 1, 1], 0.25,
            ),
        );
        assert!(d.is_empty(), "partial dst/x overlap must reject");

        // do_add=1, do_scale=1 sets flags bit 1 (add_and_scale) with pair_mode bit 0.
        let d = run_one(
            &f_add_scale,
            [8, 512, 1],
            [64, 1, 1],
            make_ka(
                &f_add_scale.metadata, x, dst, 128, 512, 1, 128, 1024,
                0, 0, 0, [1, 1, 1, 1],
                add, 0, 0, [256, 1, 1, 1], 0.5,
            ),
        );
        assert_eq!(d.len(), 1);
        assert_eq!(u32::from_le_bytes(d[0].4[104..108].try_into().unwrap()), 3);
        assert_eq!(f32::from_le_bytes(d[0].4[100..104].try_into().unwrap()), 0.5);

        // Eager `ctx.launch_kernel` path intercepts both 2D shapes and excludes 1D `grid_dim[1]==1`.
        fn pack_slices<'a>(ka: &'a [u8], meta: &amda_elf::KernelMetadata) -> Vec<&'a [u8]> {
            meta.args
                .iter()
                .map(|arg| &ka[arg.offset as usize..arg.offset as usize + arg.size as usize])
                .collect()
        }
        let ka_e1 = make_ka(
            &f_mul.metadata, x, dst, 2048, 512, 1, 2048, 8192,
            mul, 2048, 0, [2048, 1, 1, 1],
            0, 0, 0, [1, 1, 1, 1], 1.0,
        );
        let ka_e2 = make_ka(
            &f_scale.metadata, x, dst, 128, 512, 1, 128, 1024,
            0, 0, 0, [1, 1, 1, 1],
            0, 0, 0, [1, 1, 1, 1], 0.25,
        );
        let ka_1d = make_ka(
            &f_mul.metadata, x, dst, 2048, 1, 1, 2048, 8192,
            mul, 2048, 0, [2048, 1, 1, 1],
            0, 0, 0, [1, 1, 1, 1], 1.0,
        );
        rec.dispatched.lock().unwrap().clear();
        ctx.launch_kernel(&f_mul, [4, 512, 1], [512, 1, 1], 0, None, &pack_slices(&ka_e1, &f_mul.metadata))
            .unwrap();
        ctx.launch_kernel(&f_scale, [8, 512, 1], [64, 1, 1], 0, None, &pack_slices(&ka_e2, &f_scale.metadata))
            .unwrap();
        ctx.launch_kernel(&f_mul, [4, 1, 1], [512, 1, 1], 0, None, &pack_slices(&ka_1d, &f_mul.metadata))
            .unwrap();
        ctx.synchronize().unwrap();
        {
            let d = rec.dispatched.lock().unwrap();
            assert_eq!(d.len(), 3, "eager path must intercept 2D and 1D bx>=4 by default");
            assert_eq!(d[0].0, amda_compiler::GGML_RMS_NORM_F32_W64_KERNEL_NAME);
            assert_eq!(d[0].1, [4 * 64, 512, 1]);
            assert_eq!(d[1].0, amda_compiler::GGML_RMS_NORM_F32_W64_KERNEL_NAME);
            assert_eq!(d[1].1, [4 * 64, 512, 1]);
            assert_eq!(f32::from_le_bytes(d[1].4[100..104].try_into().unwrap()), 0.25);
            assert_eq!(d[2].0, amda_compiler::GGML_RMS_NORM_F32_W64_KERNEL_NAME);
            assert_eq!(d[2].1, [4 * 64, 1, 1]);
        }

        // Eager path honors AMDA_RMS_NORM_BX4=0 (excludes 1D bx=4 while keeping 2D).
        {
            let _g_bx4 = EnvVarGuard::set("AMDA_RMS_NORM_BX4", "0");
            rec.dispatched.lock().unwrap().clear();
            ctx.launch_kernel(&f_mul, [4, 512, 1], [512, 1, 1], 0, None, &pack_slices(&ka_e1, &f_mul.metadata))
                .unwrap();
            ctx.launch_kernel(&f_mul, [4, 1, 1], [512, 1, 1], 0, None, &pack_slices(&ka_1d, &f_mul.metadata))
                .unwrap();
            ctx.synchronize().unwrap();
            let d = rec.dispatched.lock().unwrap();
            assert_eq!(d.len(), 1, "AMDA_RMS_NORM_BX4=0 must exclude 1D bx=4 on eager path");
            assert_eq!(d[0].1, [4 * 64, 512, 1]);
        }

        // Eager path honors AMDA_DISABLE_RMS_NORM_2D=1.
        {
            let _g_off = EnvVarGuard::set("AMDA_DISABLE_RMS_NORM_2D", "1");
            rec.dispatched.lock().unwrap().clear();
            ctx.launch_kernel(&f_mul, [4, 512, 1], [512, 1, 1], 0, None, &pack_slices(&ka_e1, &f_mul.metadata))
                .unwrap();
            ctx.synchronize().unwrap();
            let d = rec.dispatched.lock().unwrap();
            assert!(d.is_empty(), "AMDA_DISABLE_RMS_NORM_2D=1 must disable eager interception");
        }

        ctx.unload_module(module).unwrap();
    }

    #[test]
    fn track2_mmq_few_no_fallback_fattn_select_and_lds_failsafe() {
        use amda_compiler::{
            decode_ggml_fattn_tile_launch, parse_ggml_fattn_tile_symbol, GgmlMmQuantType,
            MmqTileVariant, GGML_FATTN_KERNARG_BYTES, GGML_FATTN_LEGACY_KERNARG_BYTES,
            GGML_FATTN_MFMA_BR,
        };
        use amda_elf::{KernelArgMetadata, KernelMetadata};
        use amda_hal::{CodeObjectId, KernelHandle};

        let empty_mmq = crate::module::MmqNativeTable {
            code_object: CodeObjectId(1),
            kernels: std::collections::HashMap::new(),
        };
        assert!(empty_mmq
            .get_with_fallback(MmqTileVariant::FewT64x32Sb, GgmlMmQuantType::Q8_0)
            .is_none());
        assert!(empty_mmq
            .get_with_fallback(MmqTileVariant::FewIdT64x32Sb, GgmlMmQuantType::Q8_0)
            .is_none());

        let mk_entry = |h: u64, name: &str, ka_sz: u32, threads: u32| crate::module::MmvqNativeEntry {
            handle: KernelHandle(h),
            metadata: KernelMetadata {
                name: name.to_owned(),
                symbol: format!("{name}.kd"),
                kernarg_segment_size: ka_sz,
                group_segment_fixed_size: 8256,
                private_segment_fixed_size: 0,
                wavefront_size: 64,
                max_flat_workgroup_size: threads,
                args: Vec::new(),
            },
        };
        let mut sizes = [4u32; 39];
        for s in sizes.iter_mut().take(9) {
            *s = 8;
        }
        sizes[16] = 12;
        sizes[28] = 8;
        sizes[31] = 8;
        sizes[36] = 8;
        sizes[37] = 8;
        sizes[38] = 40;
        let mut off = 0u32;
        let args: Vec<KernelArgMetadata> = sizes
            .iter()
            .map(|&sz| {
                let a = KernelArgMetadata {
                    name: format!("a_{off}"),
                    offset: off,
                    size: sz,
                    value_kind: if sz == 8 {
                        amda_elf::ValueKind::GlobalBuffer
                    } else {
                        amda_elf::ValueKind::ByValue
                    },
                };
                off += sz;
                a
            })
            .collect();
        let sym = "_Z18flash_attn_ext_f16ILi256ELi256ELi8ELi8ELb0ELb0ELb0EL9ggml_type1ELS0_1EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed";
        let fa_meta = KernelMetadata {
            name: sym.to_owned(),
            symbol: "fa.kd".to_owned(),
            kernarg_segment_size: off,
            group_segment_fixed_size: 69_632,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 256,
            args: args.clone(),
        };
        let parsed = parse_ggml_fattn_tile_symbol(sym, &fa_meta).expect("parse ext_f16");
        let mut ka = vec![0u8; off as usize];
        let wr_u64 = |b: &mut [u8], i: usize, v: u64| {
            let o = args[i].offset as usize;
            b[o..o + 8].copy_from_slice(&v.to_le_bytes());
        };
        let wr_u32 = |b: &mut [u8], i: usize, v: u32| {
            let o = args[i].offset as usize;
            b[o..o + 4].copy_from_slice(&v.to_le_bytes());
        };
        wr_u64(&mut ka, 0, 0x1000);
        wr_u64(&mut ka, 1, 0x2000);
        wr_u64(&mut ka, 2, 0x3000);
        wr_u64(&mut ka, 7, 0x4000);
        wr_u32(&mut ka, 15, 256);
        let sq_off = args[16].offset as usize + 8;
        ka[sq_off..sq_off + 4].copy_from_slice(&1u32.to_le_bytes());
        wr_u32(&mut ka, 17, 16);
        wr_u32(&mut ka, 18, 1);
        wr_u32(&mut ka, 22, 256);
        wr_u32(&mut ka, 23, 32);
        wr_u32(&mut ka, 24, 4);
        let dec_nosink = decode_ggml_fattn_tile_launch(parsed, &fa_meta, &ka).expect("decode sq=1");
        wr_u64(&mut ka, 4, 0x5555_0000);
        let dec_sink = decode_ggml_fattn_tile_launch(parsed, &fa_meta, &ka).expect("decode sink");

        let tbl_v19 = crate::module::FattnNativeTable {
            code_object: CodeObjectId(2),
            prefill: Some(mk_entry(1, "prefill", GGML_FATTN_KERNARG_BYTES, 256)),
            prefill_bf16_br: GGML_FATTN_MFMA_BR,
            prefill_d256: Some(mk_entry(2, "d256", GGML_FATTN_KERNARG_BYTES, 256)),
            short_query: Some(mk_entry(3, "short", GGML_FATTN_KERNARG_BYTES, 256)),
        };
        let (e, g, b, ka_len) = tbl_v19.select_for_launch(&dec_nosink).expect("select short");
        assert_eq!(e.handle.0, 3);
        assert_eq!(g, [1, 16, 1]);
        assert_eq!(b, [256, 1, 1]);
        assert_eq!(ka_len, GGML_FATTN_KERNARG_BYTES as usize);

        let tbl_v17 = crate::module::FattnNativeTable {
            code_object: CodeObjectId(3),
            prefill: Some(mk_entry(10, "prefill", GGML_FATTN_LEGACY_KERNARG_BYTES, 256)),
            prefill_bf16_br: GGML_FATTN_MFMA_BR,
            prefill_d256: Some(mk_entry(11, "d256", GGML_FATTN_LEGACY_KERNARG_BYTES, 256)),
            short_query: None,
        };
        let (e, _, _, ka_len) = tbl_v17.select_for_launch(&dec_nosink).expect("legacy fallback");
        assert_eq!(e.handle.0, 11);
        assert_eq!(ka_len, GGML_FATTN_LEGACY_KERNARG_BYTES as usize);
        assert!(tbl_v17.select_for_launch(&dec_sink).is_none());

        let rt = Runtime::with_backend(Arc::new(MockBackend::with_isa(IsaTarget::Gfx942)));
        let ctx = rt.create_context(0).expect("mock ctx");
        let ptx = ".version 8.0\n.target sm_80\n.address_size 64\n.visible .entry big_lds(.param .u64 p) { ret; }\n";
        let module = ctx.load_module(ptx.as_bytes()).expect("load ptx");
        let func = module.get_function("big_lds").expect("get func");
        let buf = ctx.alloc(64).expect("malloc");
        let err = ctx
            .launch_kernel(&func, [1, 1, 1], [32, 1, 1], 128 * 1024, None, &[&buf.to_le_bytes()])
            .expect_err("must reject > lds_bytes_per_cu");
        assert!(matches!(err, RuntimeError::InvalidArgument(_)));
        ctx.free(buf).expect("free");
        ctx.unload_module(module).expect("unload");
    }

    #[test]
    fn track2_stream_k_fattn_graph_uniform_to_general_inplace_update() {
        use amda_compiler::{GGML_FATTN_F16, GGML_FATTN_KERNARG_BYTES, GGML_FATTN_MFMA_BR};
        use amda_elf::{KernelArgMetadata, KernelMetadata};
        use amda_hal::{CodeObjectId, KernelHandle};

        let rt = Runtime::with_backend(Arc::new(MockBackend::with_isa(IsaTarget::Gfx942)));
        let ctx = rt.create_context(0).expect("mock ctx");
        let mk_args = |sizes: &[u32]| {
            let mut o = 0u32;
            sizes
                .iter()
                .map(|&sz| {
                    let a = KernelArgMetadata {
                        name: format!("a_{o}"),
                        offset: o,
                        size: sz,
                        value_kind: if sz == 8 {
                            amda_elf::ValueKind::GlobalBuffer
                        } else {
                            amda_elf::ValueKind::ByValue
                        },
                    };
                    o += sz;
                    a
                })
                .collect::<Vec<_>>()
        };
        let mut fa_sizes = [4u32; 39];
        for s in fa_sizes.iter_mut().take(9) {
            *s = 8;
        }
        fa_sizes[16] = 12;
        fa_sizes[28] = 8;
        fa_sizes[31] = 8;
        fa_sizes[36] = 8;
        fa_sizes[37] = 8;
        fa_sizes[38] = 40;
        let fa_args = mk_args(&fa_sizes);
        let fa_ka_sz: u32 = fa_sizes.iter().sum();
        let sym = "_Z18flash_attn_ext_f16ILi256ELi256ELi8ELi8ELb0ELb0ELb0EL9ggml_type1ELS0_1EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed";
        let fa_meta = KernelMetadata {
            name: sym.to_owned(),
            symbol: "fa.kd".to_owned(),
            kernarg_segment_size: fa_ka_sz,
            group_segment_fixed_size: 69_632,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 256,
            args: fa_args.clone(),
        };
        let parsed = amda_compiler::parse_ggml_fattn_tile_symbol(sym, &fa_meta).unwrap();
        let fa_func = crate::module::KernelFunction {
            name: sym.to_owned(),
            handle: KernelHandle(0x1001),
            warp_packed_handle: None,
            warp_packed_lds_bytes: 0,
            mmvq_symbol: None,
            mmq_symbol: None,
            mmq_few_symbol: None,
            is_mmq_fixup: false,
            fattn_tile_symbol: Some(parsed),
            is_fattn_stream_k: true,
            is_fattn_stream_k_fixup: false,
            is_fattn_combine: false,
            bf16_gemv_symbol: None,
            topk_moe_symbol: None,
            gdn_symbol: None,
            gdn_mma_symbol: None,
            is_concat_non_cont_u32: false,
            is_dequant_q4_k_f16: false,
            is_dequant_q5_k_f16: false,
            is_dequant_iq4_xs_f16: false,
            is_cvt_f32_to_f16_v4: false,
            is_cvt_f16_to_f32_v4: false,
            dsv4_hc_pre_symbol: None,
            dsv4_hc_post_symbol: None,
            quantize_mmq_symbol: None,
            mm_ids_helper_symbol: None,
            moe_weighted_reduction_symbol: None,
            ssm_conv_state_symbol: None,
            metadata: fa_meta,
            ir_kernel: None,
            tier: amda_compiler::CompileTier::Tier1Optimizing,
            regalloc: None,
        };
        let mk_fixup = |h: u64, name: &str, sizes: &[u32]| crate::module::KernelFunction {
            name: name.to_owned(),
            handle: KernelHandle(h),
            is_fattn_stream_k: false,
            is_fattn_stream_k_fixup: true,
            fattn_tile_symbol: None,
            metadata: KernelMetadata {
                name: name.to_owned(),
                symbol: format!("{name}.kd"),
                kernarg_segment_size: sizes.iter().sum(),
                group_segment_fixed_size: 0,
                private_segment_fixed_size: 0,
                wavefront_size: 64,
                max_flat_workgroup_size: 256,
                args: mk_args(sizes),
            },
            ..fa_func.clone()
        };
        let fix_u = mk_fixup(
            0x2001,
            "_Z33flash_attn_stream_k_fixup_uniformILi256ELi8ELi8EEvPfPK6float2iiiiii5uint3S4_S4_",
            &[8, 8, 4, 4, 4, 4, 4, 4, 12, 12, 12],
        );
        let fix_g = mk_fixup(
            0x2002,
            "_Z33flash_attn_stream_k_fixup_generalILi256ELi8ELi8EEvPfPK6float2iiii5uint3S4_S4_S4_",
            &[8, 8, 4, 4, 4, 4, 12, 12, 12, 12],
        );

        let dst_buf = ctx.alloc(4096).unwrap();
        let meta_buf = ctx.alloc(4096).unwrap();
        let mut fa_ka = vec![0u8; fa_ka_sz as usize];
        let wr_u64 = |b: &mut [u8], i: usize, v: u64| {
            let o = fa_args[i].offset as usize;
            b[o..o + 8].copy_from_slice(&v.to_le_bytes());
        };
        let wr_u32 = |b: &mut [u8], i: usize, v: u32| {
            let o = fa_args[i].offset as usize;
            b[o..o + 4].copy_from_slice(&v.to_le_bytes());
        };
        wr_u64(&mut fa_ka, 0, dst_buf);
        wr_u64(&mut fa_ka, 1, dst_buf);
        wr_u64(&mut fa_ka, 2, dst_buf);
        wr_u64(&mut fa_ka, 7, dst_buf);
        wr_u64(&mut fa_ka, 8, meta_buf);
        wr_u32(&mut fa_ka, 15, 256);
        let sq_off = fa_args[16].offset as usize + 8;
        fa_ka[sq_off..sq_off + 4].copy_from_slice(&1u32.to_le_bytes());
        wr_u32(&mut fa_ka, 17, 16);
        wr_u32(&mut fa_ka, 18, 1);
        wr_u32(&mut fa_ka, 22, 256);
        wr_u32(&mut fa_ka, 23, 64);
        wr_u32(&mut fa_ka, 24, 4);

        let mut fix_ka = vec![0u8; fix_u.metadata.kernarg_segment_size as usize];
        fix_ka[0..8].copy_from_slice(&dst_buf.to_le_bytes());
        fix_ka[8..16].copy_from_slice(&meta_buf.to_le_bytes());

        let native_tbl = Arc::new(crate::module::FattnNativeTable {
            code_object: CodeObjectId(99),
            prefill: None,
            prefill_bf16_br: GGML_FATTN_MFMA_BR,
            prefill_d256: None,
            short_query: Some(crate::module::MmvqNativeEntry {
                handle: KernelHandle(0xB000_0001),
                metadata: KernelMetadata {
                    name: GGML_FATTN_F16.to_owned(),
                    symbol: format!("{GGML_FATTN_F16}.kd"),
                    kernarg_segment_size: GGML_FATTN_KERNARG_BYTES,
                    group_segment_fixed_size: 8256,
                    private_segment_fixed_size: 0,
                    wavefront_size: 64,
                    max_flat_workgroup_size: 256,
                    args: amda_compiler::ggml_fattn_kernel_args(),
                },
            }),
        });

        let mut g1 = ExecutionGraph::new();
        let n0 = g1
            .add_kernel_node(&fa_func, [4, 1, 1], [256, 1, 1], 0, fa_ka.clone(), &[])
            .unwrap();
        g1.add_kernel_node(&fix_u, [4, 1, 1], [256, 1, 1], 0, fix_ka.clone(), &[n0])
            .unwrap();
        let compiler = amda_compiler::Compiler::with_cache_dir(None);
        let promoted = std::collections::HashMap::new();
        let exec = g1
            .instantiate_from_context(
                ctx.backend().clone(),
                ctx.memory_pool(),
                &compiler,
                ctx.device_info().isa,
                ctx.device_index(),
                ctx.device_info().features.compute_units,
                false,
                &promoted,
                None,
                None,
                Some(native_tbl),
                Arc::new(std::sync::Mutex::new(std::collections::HashSet::new())),
                Arc::new(std::sync::Mutex::new(Vec::new())),
            )
            .expect("instantiate stream-k fattn graph");
        assert_eq!(exec.step_count(), 1, "stream-k fixup must be elided");

        let mut g2 = ExecutionGraph::new();
        let m0 = g2
            .add_kernel_node(&fa_func, [4, 1, 1], [256, 1, 1], 0, fa_ka, &[])
            .unwrap();
        let mut fix_g_ka = vec![0u8; fix_g.metadata.kernarg_segment_size as usize];
        fix_g_ka[0..8].copy_from_slice(&dst_buf.to_le_bytes());
        fix_g_ka[8..16].copy_from_slice(&meta_buf.to_le_bytes());
        g2.add_kernel_node(&fix_g, [4, 1, 1], [256, 1, 1], 0, fix_g_ka, &[m0])
            .unwrap();
        let updated = exec
            .try_update_in_place(&g2)
            .expect("in-place update across uniform->general");
        assert!(updated);

        ctx.free(dst_buf).unwrap();
        ctx.free(meta_buf).unwrap();
    }
}
