//! AMDA Hardware Abstraction Layer: 64-byte AQL packets & ring buffer,
//! Linux `/dev/kfd` ioctls & topology discovery, and Virtual AMD GPU (`MockBackend`).

pub mod aql;
pub mod backend;
pub mod device;
pub mod error;
pub mod kfd;
pub mod mock;
pub mod sdma;

pub use aql::{
    decode_aql_header, encode_aql_header, AqlPacketType, AqlRingBuffer, BarrierAndPacket,
    FenceScope, KernelDispatchPacket,
};
pub use backend::{CodeObjectId, DeviceBackend, ExportedDmabuf, KernelHandle, QueueId, SignalId};
pub use device::{DeviceInfo, HardwareFeatures};
pub use error::HalError;
pub use kfd::{
    aql_ring_has_space, build_kfd_sdma_create_queue_args, compute_hsaco_load_layout,
    compute_kfd_ioc_alloc_size, compute_kfd_queue_buffer_sizes, decode_gfx_target_version,
    device_info_from_kfd, discover_kfd_gpu_io_links, discover_kfd_topology_devices,
    discover_kfd_topology_nodes, parse_kfd_io_link_properties, parse_kfd_mem_bank_properties,
    parse_kfd_mem_bank_sizes, parse_kfd_topology_properties,
    patch_kernel_descriptor_entry_offset, resolve_hsaco_kernel_symbols,
    resolve_kernel_text_entry_offset, select_kfd_alloc_flags, try_open_kfd_backend,
    HsacoLoadLayout, HsaSignalStruct, KfdEventData, KfdGpuVaAllocator, KfdIoLink,
    KfdIoctlCreateEventArgs, KfdIoctlExportDmabufArgs, KfdIoctlImportDmabufArgs, KfdNodeProps,
    KfdQueueBufferSizes, ResolvedKernelSymbol, AMDKFD_IOC_EXPORT_DMABUF,
    AMDKFD_IOC_IMPORT_DMABUF, AMD_QUEUE_PROPERTIES_ENABLE_PROFILING, AMD_QUEUE_PROPERTIES_IS_PTR64,
    AMD_QUEUE_PROPERTIES_OFFSET, AMD_QUEUE_READ_DISPATCH_ID_OFFSET,
    AMD_QUEUE_WRITE_DISPATCH_ID_OFFSET, KFD_DOORBELL_PROCESS_SLICE, KFD_IOC_EVENT_SIGNAL,
    KFD_IOLINK_TYPE_PCIE, KFD_IOLINK_TYPE_XGMI, KFD_SDMA_RING_RPTR_OFFSET,
    KFD_SDMA_RING_WPTR_OFFSET, KFD_SIGNAL_EVENT_LIMIT,
};
pub use mock::{MockBackend, MockStats};
pub use sdma::{
    encode_sdma_const_fill_packet, encode_sdma_copy_linear_packet, encode_sdma_fence_packet,
    encode_sdma_nop_header, encode_sdma_poll_mem_eq_packet, encode_sdma_poll_regmem_packet,
    encode_sdma_trap_packet, plan_sdma_ring_submission, sdma_fence_header, sdma_ring_has_space,
    sdma_ring_has_space_for, SdmaEventNotification, SdmaFillSize, SdmaRingEncoder,
    SdmaRingSubmissionPlan, SDMA_COPY_LINEAR_HEADER, SDMA_DEFAULT_RING_BYTES,
    SDMA_DTOD_THRESHOLD_BYTES, SDMA_FENCE_MTYPE_UC, SDMA_MAX_COPY_CHUNK_BYTES,
    SDMA_NOP_MAX_DWORDS, SDMA_OP_CONST_FILL, SDMA_OP_COPY, SDMA_OP_FENCE, SDMA_OP_NOP,
    SDMA_OP_POLL_REGMEM, SDMA_OP_TRAP, SDMA_POLL_REGMEM_DEFAULT_INTERVAL,
    SDMA_POLL_REGMEM_DEFAULT_RETRY_COUNT, SDMA_POLL_REGMEM_FUNC_EQ,
    SDMA_POLL_REGMEM_HEADER_MEM_EQ, SDMA_POLL_REGMEM_MEM_POLL, SDMA_STAGE_THRESHOLD_BYTES,
    SDMA_STAGING_BUFFER_BYTES, SDMA_SUB_OP_COPY_LINEAR, SDMA_TRAP_INT_CONTEXT_MASK,
};

#[cfg(test)]
mod tests {
    use super::*;
    use amda_compiler::Compiler;
    use amda_elf::IsaTarget;

    #[test]
    fn aql_packet_layout_and_ring_roundtrip() {
        assert_eq!(core::mem::size_of::<KernelDispatchPacket>(), 64);
        assert_eq!(core::mem::size_of::<BarrierAndPacket>(), 64);

        let hdr = encode_aql_header(
            AqlPacketType::KernelDispatch,
            true,
            FenceScope::System,
            FenceScope::Agent,
        );
        let (ty, barrier, acq, rel) = decode_aql_header(hdr);
        assert_eq!(ty, AqlPacketType::KernelDispatch as u8);
        assert!(barrier);
        assert_eq!(acq, FenceScope::System);
        assert_eq!(rel, FenceScope::Agent);

        let ring = AqlRingBuffer::new(16);
        let pkt = KernelDispatchPacket {
            header: hdr,
            setup: 1,
            workgroup_size_x: 256,
            workgroup_size_y: 1,
            workgroup_size_z: 1,
            reserved0: 0,
            grid_size_x: 1024,
            grid_size_y: 1,
            grid_size_z: 1,
            private_segment_size: 0,
            group_segment_size: 0,
            kernel_object: 42,
            kernarg_address: 0x1000,
            reserved2: 0,
            completion_signal: 7,
        };
        let slot = ring.push_packet(&pkt.to_bytes()).expect("push succeeds");
        assert_eq!(slot, 0);
        let popped = ring.pop_packet().expect("pop succeeds");
        assert_eq!(KernelDispatchPacket::from_bytes(&popped), pkt);
        assert!(ring.pop_packet().is_none());
    }

    #[test]
    fn kfd_sysfs_topology_parser_skips_cpu_and_parses_gpus() {
        let cpu_node = "\
cpu_cores_count 16
simd_count 0
gfx_target_version 0
";
        assert!(parse_kfd_topology_properties(cpu_node).is_none());

        let rx7900_node = "\
gpu_id 48392
simd_count 192
simd_per_cu 2
max_waves_per_simd 16
lds_size_in_kb 64
gfx_target_version 110000
local_mem_size 25769803776
drm_render_minor 128
";
        let props = parse_kfd_topology_properties(rx7900_node).expect("GPU node must parse");
        assert_eq!(props.gpu_id, 48392);
        let info = device_info_from_kfd(0, &props).expect("device info");
        assert_eq!(info.isa, IsaTarget::Gfx1100);
        assert_eq!(info.features.compute_units, 96);
        assert!(info.features.wave32);
        assert!(info.features.wmma);

        let mi300_node = "\
gpu_id 99123
simd_count 1216
simd_per_cu 4
max_waves_per_simd 8
lds_size_in_kb 64
gfx_target_version 90402
local_mem_size 206158430208
";
        let mi_props = parse_kfd_topology_properties(mi300_node).expect("MI300X node must parse");
        let mi_info = device_info_from_kfd(0, &mi_props).expect("MI300X device info");
        assert_eq!(mi_info.isa, IsaTarget::Gfx942);
        assert!(mi_info.features.mfma);
        assert!(mi_info.features.fp8);
        assert!(!mi_info.features.wave32);

        let r780m_node = "\
gpu_id 27701
simd_count 24
simd_per_cu 2
max_waves_per_simd 16
lds_size_in_kb 64
gfx_target_version 110003
local_mem_size 0
";
        let apu_props =
            parse_kfd_topology_properties(r780m_node).expect("gfx1103 APU node must parse");
        let apu_info = device_info_from_kfd(0, &apu_props).expect("gfx1103 device info");
        assert_eq!(apu_info.isa, IsaTarget::Gfx1103);
        assert_eq!(apu_info.features.compute_units, 12);
        assert!(apu_info.features.wave32);
        assert!(apu_info.features.wmma);
        assert!(apu_info.features.unified_memory);

        // 128 GB Strix Halo (`gfx1151` = `110501`, 40 RDNA3.5 CUs = 80 SIMDs) with unified GTT capacity
        let strix_halo_node = "\
gpu_id 55151
simd_count 80
simd_per_cu 2
max_waves_per_simd 16
lds_size_in_kb 64
gfx_target_version 110501
local_mem_size 536870912
marketing_name AMD Radeon 8060S Graphics
";
        let mut strix_props = parse_kfd_topology_properties(strix_halo_node)
            .expect("Strix Halo gfx1151 node must parse");
        let (sys_fb, sys_unified) =
            parse_kfd_mem_bank_sizes("heap_type 0\nsize_in_bytes 137438953472\n");
        assert_eq!(sys_fb, 0);
        assert_eq!(sys_unified, 128 * 1024 * 1024 * 1024);
        strix_props.unified_mem_bytes = sys_unified;
        let strix_info = device_info_from_kfd(0, &strix_props).expect("Strix Halo device info");
        assert_eq!(strix_info.isa, IsaTarget::Gfx1151);
        assert_eq!(strix_info.features.compute_units, 40);
        assert!(strix_info.features.wave32);
        assert!(strix_info.features.wmma);
        assert!(strix_info.features.unified_memory);
        assert_eq!(strix_info.vram_bytes, 128 * 1024 * 1024 * 1024);

        // Strix Point (`gfx1150` = `110500`) and CDNA4 MI350X (`gfx950` = `90500`)
        assert_eq!(decode_gfx_target_version(110500).unwrap(), IsaTarget::Gfx1150);
        assert_eq!(decode_gfx_target_version(110502).unwrap(), IsaTarget::Gfx1151);
        assert_eq!(decode_gfx_target_version(90500).unwrap(), IsaTarget::Gfx950);
        assert_eq!(decode_gfx_target_version(120000).unwrap(), IsaTarget::Gfx1200);
        assert_eq!(decode_gfx_target_version(120001).unwrap(), IsaTarget::Gfx1201);
        assert!(decode_gfx_target_version(120002).is_err());
        assert!(decode_gfx_target_version(120100).is_err());
        assert!(decode_gfx_target_version(100306).is_err());
    }

    #[test]
    fn mock_mmu_bounds_checking_and_aql_dispatch() {
        let backend = MockBackend::with_isa(IsaTarget::Gfx1100);
        let ptr = backend.alloc_vram(0, 16, 256).expect("alloc 16 bytes");
        backend
            .copy_htod(0, ptr, &[1, 2, 3, 4, 5, 6, 7, 8])
            .expect("valid write");

        let mut bad_buf = [0u8; 32];
        assert!(matches!(
            backend.copy_dtoh(0, &mut bad_buf, ptr),
            Err(HalError::MemoryAccessFault { .. })
        ));

        // Direct AQL ring dispatch of a shared-memory barrier kernel
        let ptx = r#"
            .version 7.8
            .target sm_80
            .address_size 64
            .visible .entry lds_copy(.param .u64 out_ptr) {
                .shared .align 4 .f32 smem[4];
                .reg .b32 %r<3>;
                .reg .f32 %f<3>;
                .reg .b64 %rd<5>;
                ld.param.u64 %rd1, [lds_copy_param_0];
                mov.u32 %r0, %tid.x;
                cvt.rn.f32.u32 %f0, %r0;
                mul.wide.u32 %rd2, %r0, 4;
                mov.u64 %rd3, smem;
                add.u64 %rd3, %rd3, %rd2;
                st.shared.f32 [%rd3], %f0;
                bar.sync 0;
                xor.b32 %r1, %r0, 1;
                mul.wide.u32 %rd4, %r1, 4;
                mov.u64 %rd3, smem;
                add.u64 %rd3, %rd3, %rd4;
                ld.shared.f32 %f1, [%rd3];
                cvta.to.global.u64 %rd1, %rd1;
                add.u64 %rd1, %rd1, %rd2;
                st.global.f32 [%rd1], %f1;
                ret;
            }
        "#;
        // Adjust param name inside PTX so it matches `out_ptr`
        let ptx = ptx.replace("lds_copy_param_0", "out_ptr");

        let compiler = Compiler::with_cache_dir(None);
        let art = compiler.compile_ptx(&ptx, IsaTarget::Gfx1100).unwrap();
        let obj = backend.load_code_object(0, &art.hsaco).unwrap();
        let (khandle, kmeta) = backend.get_kernel(obj, "lds_copy").unwrap();

        let out_ptr = backend.alloc_vram(0, 16, 256).unwrap();
        let kernarg_ptr = backend
            .alloc_vram(0, kmeta.kernarg_segment_size as usize, 64)
            .unwrap();
        backend
            .copy_htod(0, kernarg_ptr, &out_ptr.to_le_bytes())
            .unwrap();

        let queue = backend.create_queue(0, 16).unwrap();
        let sig = backend.create_signal(1).unwrap();
        let pkt = KernelDispatchPacket {
            header: encode_aql_header(
                AqlPacketType::KernelDispatch,
                true,
                FenceScope::System,
                FenceScope::System,
            ),
            setup: 1,
            workgroup_size_x: 4,
            workgroup_size_y: 1,
            workgroup_size_z: 1,
            reserved0: 0,
            grid_size_x: 4, // total work-items = 4
            grid_size_y: 1,
            grid_size_z: 1,
            private_segment_size: 0,
            group_segment_size: kmeta.group_segment_fixed_size,
            kernel_object: khandle.0,
            kernarg_address: kernarg_ptr,
            reserved2: 0,
            completion_signal: sig.0,
        };
        backend.submit_aql_packet(queue, &pkt.to_bytes()).unwrap();
        backend.signal_wait(sig, 0).unwrap();

        let mut raw_out = [0u8; 16];
        backend.copy_dtoh(0, &mut raw_out, out_ptr).unwrap();
        let vals: [f32; 4] = [
            f32::from_le_bytes(raw_out[0..4].try_into().unwrap()),
            f32::from_le_bytes(raw_out[4..8].try_into().unwrap()),
            f32::from_le_bytes(raw_out[8..12].try_into().unwrap()),
            f32::from_le_bytes(raw_out[12..16].try_into().unwrap()),
        ];
        assert_eq!(vals, [1.0, 0.0, 3.0, 2.0]);
    }

    #[test]
    fn kfd_gpu_va_allocator_flags_and_descriptor_patch() {
        assert_eq!(core::mem::size_of::<HsaSignalStruct>(), 64);
        assert_eq!(core::mem::align_of::<HsaSignalStruct>(), 64);
        assert_ne!(kfd::AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, 0);
        assert_ne!(kfd::AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, 0);
        assert_ne!(kfd::AMDKFD_IOC_WAIT_EVENTS, 0);

        // Flag selection: APU vs dGPU
        let apu_flags = select_kfd_alloc_flags(true, true, false);
        assert_ne!(apu_flags & kfd::KFD_IOC_ALLOC_MEM_FLAGS_GTT, 0);
        assert_ne!(apu_flags & kfd::KFD_IOC_ALLOC_MEM_FLAGS_COHERENT, 0);
        assert_ne!(apu_flags & kfd::KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE, 0);

        let dgpu_flags = select_kfd_alloc_flags(false, false, false);
        assert_ne!(dgpu_flags & kfd::KFD_IOC_ALLOC_MEM_FLAGS_VRAM, 0);
        assert_ne!(dgpu_flags & kfd::KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC, 0);
        assert_eq!(dgpu_flags & kfd::KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE, 0);

        let dgpu_ctrl_flags = select_kfd_alloc_flags(false, false, true);
        assert_ne!(dgpu_ctrl_flags & kfd::KFD_IOC_ALLOC_MEM_FLAGS_GTT, 0);
        assert_ne!(dgpu_ctrl_flags & kfd::KFD_IOC_ALLOC_MEM_FLAGS_COHERENT, 0);
        assert_eq!(dgpu_ctrl_flags & kfd::KFD_IOC_ALLOC_MEM_FLAGS_VRAM, 0);

        let dgpu_exec_flags = select_kfd_alloc_flags(false, true, false);
        assert_ne!(dgpu_exec_flags & kfd::KFD_IOC_ALLOC_MEM_FLAGS_VRAM, 0);
        assert_ne!(dgpu_exec_flags & kfd::KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE, 0);

        // AQL ring wrap backpressure (`read_dispatch_id` vs `write_idx`)
        assert!(aql_ring_has_space(0, 0, 64));
        assert!(aql_ring_has_space(63, 0, 64));
        assert!(!aql_ring_has_space(64, 0, 64));
        assert!(aql_ring_has_space(64, 1, 64));
        assert!(aql_ring_has_space(5, u64::MAX - 10, 64));
        assert!(!aql_ring_has_space(u64::MAX.wrapping_add(65), u64::MAX, 64));

        // Page-aligned GPUVM VA allocator + neighbor coalescing
        let mut alloc = KfdGpuVaAllocator::new(0x10_0000, 0x20_0000);
        let a = alloc.alloc(8192, 4096).unwrap();
        let b = alloc.alloc(4096, 4096).unwrap();
        let c = alloc.alloc(4096, 8192).unwrap();
        assert_eq!(a % 4096, 0);
        assert_eq!(c % 8192, 0);
        alloc.free(b, 4096);
        alloc.free(a, 8192);
        // After coalescing a + b (12 KiB), allocating 12 KiB reuses `a`
        let reused = alloc.alloc(12 * 1024, 4096).unwrap();
        assert_eq!(reused, a);

        // Descriptor entry patching (`kernel_code_entry_byte_offset` at [16..24])
        let mut kd = [0u8; 64];
        patch_kernel_descriptor_entry_offset(&mut kd, 0x4000_0000, 0x4000_0280).unwrap();
        let patched = i64::from_le_bytes(kd[16..24].try_into().unwrap());
        assert_eq!(patched, 0x280);
    }

    #[test]
    fn kfd_va_allocator_alloc_fresh_skips_free_list() {
        let mut fresh_bump = KfdGpuVaAllocator::new(0x10_0000, 0x20_0000);
        let fb0 = fresh_bump.alloc_fresh(8192, 4096).unwrap();
        fresh_bump.free(fb0, 8192);
        let fb1 = fresh_bump.alloc_fresh(4096, 4096).unwrap();
        assert!(fb1 >= fb0 + 8192);

        let mut fresh_ranged = KfdGpuVaAllocator::from_ranges(&[(0x10_0000, 0x20_0000)]);
        let d0 = fresh_ranged.alloc(8192, 4096).unwrap();
        let _d1 = fresh_ranged.alloc(8192, 4096).unwrap();
        fresh_ranged.free(d0, 8192);
        let fr0 = fresh_ranged.alloc_fresh(4096, 4096).unwrap();
        let fr1 = fresh_ranged.alloc_fresh(4096, 4096).unwrap();
        assert_ne!(fr0, d0);
        assert_ne!(fr1, d0);
        assert!(fr1 + 4096 <= fr0);
    }

    #[test]
    fn mi300x_xcc_mem_banks_queue_sizes_and_entry_offset() {
        let mi300x_node = "\
gpu_id 51200
simd_count 1216
simd_per_cu 4
max_waves_per_simd 8
lds_size_in_kb 64
gfx_target_version 90402
num_xcc 8
local_mem_size 0
";
        let props = parse_kfd_topology_properties(mi300x_node).expect("MI300X props");
        assert_eq!(props.num_xcc, 8);
        assert_eq!(props.vram_bytes, 0);

        // Fallback mem_banks parsing: public HBM + ignores LDS bank -> 192 GiB
        let fb_bank = "\
heap_type 1
size_in_bytes 206158430208
flags 0
width 8192
";
        let lds_bank = "\
heap_type 4
size_in_bytes 65536
";
        let total_vram =
            parse_kfd_mem_bank_properties(fb_bank) + parse_kfd_mem_bank_properties(lds_bank);
        assert_eq!(total_vram, 192 * 1024 * 1024 * 1024);

        let q_sizes = compute_kfd_queue_buffer_sizes(304, 32, props.num_xcc);
        assert_eq!(q_sizes.eop_bytes, 8 * 4096);
        assert_eq!(q_sizes.ctl_stack_bytes % (8 * 4096), 0);
        assert_eq!(q_sizes.ctx_save_restore_bytes % (8 * 4096), 0);
        assert!(q_sizes.ctx_save_restore_bytes > q_sizes.ctl_stack_bytes + 304 * 1024 * 1024);

        // Raw ld.lld layout (.rodata @ 0x1E80, .text @ 0x3000 len 0x2000; f16 @ 0x3900 from kd[1] @ 0x1EC0)
        assert_eq!(
            resolve_kernel_text_entry_offset(0x1E80, 0x3000, 0x2000, 0, 0x1180),
            0x0
        );
        assert_eq!(
            resolve_kernel_text_entry_offset(0x1E80, 0x3000, 0x2000, 64, 0x1A40),
            0x0900
        );

        // Repacked AMDA HSACO (.text @ 0x1000 len 0x2000, .rodata @ 0x3000; already .text-relative)
        assert_eq!(
            resolve_kernel_text_entry_offset(0x3000, 0x1000, 0x2000, 0, 0),
            0x0
        );
        assert_eq!(
            resolve_kernel_text_entry_offset(0x3000, 0x1000, 0x2000, 64, 0x0900),
            0x0900
        );
    }

    #[test]
    fn kfd_event_data_uapi_layout_and_mock_signal_timestamps() {
        // Verify Linux `uapi/linux/kfd_ioctl.h` `struct kfd_event_data` ABI layout
        assert_eq!(core::mem::size_of::<KfdEventData>(), 48);
        assert_eq!(core::mem::align_of::<KfdEventData>(), 8);
        assert_eq!(core::mem::offset_of!(KfdEventData, payload), 0);
        assert_eq!(core::mem::offset_of!(KfdEventData, kfd_event_data_ext), 32);
        assert_eq!(core::mem::offset_of!(KfdEventData, event_id), 40);
        assert_eq!(core::mem::offset_of!(KfdEventData, pad), 44);
        assert_eq!(KFD_IOC_EVENT_SIGNAL, 0);
        assert_eq!(KFD_SIGNAL_EVENT_LIMIT, 4096);

        // Verify MockBackend::signal_timestamps_ns across KernelDispatch and BarrierAnd packets
        let backend = MockBackend::with_isa(IsaTarget::Gfx1100);
        assert!(matches!(
            backend.signal_timestamps_ns(SignalId(999_999)),
            Err(HalError::InvalidHandle("signal"))
        ));

        let ptx = r#"
            .version 7.8
            .target sm_80
            .address_size 64
            .visible .entry write_one(.param .u64 out_ptr) {
                .reg .b32 %r<2>;
                .reg .b64 %rd<3>;
                ld.param.u64 %rd1, [out_ptr];
                cvta.to.global.u64 %rd2, %rd1;
                mov.u32 %r1, 42;
                st.global.u32 [%rd2], %r1;
                ret;
            }
        "#;
        let compiler = Compiler::with_cache_dir(None);
        let art = compiler.compile_ptx(ptx, IsaTarget::Gfx1100).unwrap();
        let obj = backend.load_code_object(0, &art.hsaco).unwrap();
        let (khandle, kmeta) = backend.get_kernel(obj, "write_one").unwrap();

        let out_ptr = backend.alloc_vram(0, 16, 256).unwrap();
        let kernarg_ptr = backend
            .alloc_vram(0, kmeta.kernarg_segment_size as usize, 64)
            .unwrap();
        backend
            .copy_htod(0, kernarg_ptr, &out_ptr.to_le_bytes())
            .unwrap();

        let queue = backend.create_queue(0, 16).unwrap();
        let dispatch_sig = backend.create_signal(1).unwrap();
        let barrier_sig = backend.create_signal(1).unwrap();

        // Newly created signals have no timestamps yet.
        assert_eq!(backend.signal_timestamps_ns(dispatch_sig).unwrap(), None);
        assert_eq!(backend.signal_timestamps_ns(barrier_sig).unwrap(), None);

        let dispatch_pkt = KernelDispatchPacket {
            header: encode_aql_header(
                AqlPacketType::KernelDispatch,
                true,
                FenceScope::System,
                FenceScope::System,
            ),
            setup: 1,
            workgroup_size_x: 1,
            workgroup_size_y: 1,
            workgroup_size_z: 1,
            reserved0: 0,
            grid_size_x: 1,
            grid_size_y: 1,
            grid_size_z: 1,
            private_segment_size: 0,
            group_segment_size: kmeta.group_segment_fixed_size,
            kernel_object: khandle.0,
            kernarg_address: kernarg_ptr,
            reserved2: 0,
            completion_signal: dispatch_sig.0,
        };
        backend
            .submit_aql_packet(queue, &dispatch_pkt.to_bytes())
            .unwrap();
        backend.signal_wait(dispatch_sig, 0).unwrap();

        let (d_start, d_end) = backend
            .signal_timestamps_ns(dispatch_sig)
            .unwrap()
            .expect("dispatch signal timestamps must be recorded");
        assert!(d_end >= d_start);

        let barrier_pkt = BarrierAndPacket {
            header: encode_aql_header(
                AqlPacketType::BarrierAnd,
                true,
                FenceScope::System,
                FenceScope::System,
            ),
            reserved0: 0,
            reserved1: 0,
            dep_signal: [dispatch_sig.0, 0, 0, 0, 0],
            reserved2: 0,
            completion_signal: barrier_sig.0,
        };
        backend
            .submit_aql_packet(queue, &barrier_pkt.to_bytes())
            .unwrap();
        backend.signal_wait(barrier_sig, 0).unwrap();

        let (b_start, b_end) = backend
            .signal_timestamps_ns(barrier_sig)
            .unwrap()
            .expect("barrier signal timestamps must be recorded");
        assert!(b_end >= b_start);
        assert!(b_start >= d_end);

        // Resetting a signal to pending clears prior completion timestamps.
        backend.signal_store(dispatch_sig, 1).unwrap();
        assert_eq!(backend.signal_timestamps_ns(dispatch_sig).unwrap(), None);
    }

    #[test]
    fn kfd_load_layout_rejects_interpreter_only_artifacts_and_accepts_native_noops() {
        use amda_compiler::{compile_tier0_native, lower_ptx_to_ir, parse_ptx};
        use amda_elf::{
            build_hsaco_with_rodata, build_ir_only_hsaco, parse_hsaco, AmdhsaKernelDescriptor,
        };

        let store_ptx = parse_ptx(
            r#"
                .version 7.8
                .target sm_80
                .address_size 64
                .visible .entry store_value(.param .u64 out) {
                    .reg .b64 %rd;
                    .reg .b32 %v;
                    ld.param.u64 %rd, [out];
                    mov.u32 %v, 42;
                    st.global.u32 [%rd], %v;
                    ret;
                }
            "#,
        )
        .unwrap();
        let noop_ptx = parse_ptx(
            r#"
                .version 7.8
                .target sm_80
                .address_size 64
                .visible .entry noop() { ret; }
            "#,
        )
        .unwrap();

        for target in [IsaTarget::Gfx1100, IsaTarget::Gfx942] {
            let ir = lower_ptx_to_ir(&store_ptx, target).unwrap();
            let meta = ir.kernels[0].metadata.clone();
            let payload = ir.to_bytes();
            let descriptor = AmdhsaKernelDescriptor::new(
                target,
                8,
                16,
                meta.group_segment_fixed_size,
                meta.kernarg_segment_size,
                0,
            );
            let endpgm = match target {
                IsaTarget::Gfx1100 => 0xBFB0_0000u32,
                _ => 0xBF81_0000u32,
            };

            // The old compiler emitted a synthetic descriptor and a lone s_endpgm for this IR.
            let legacy = build_hsaco_with_rodata(
                target,
                std::slice::from_ref(&meta),
                Some(&descriptor.to_bytes()),
                &endpgm.to_le_bytes(),
                Some(&payload),
            );
            let legacy_image = parse_hsaco(&legacy).unwrap();
            assert!(legacy_image.has_legacy_placeholder_layout());
            assert!(matches!(
                compute_hsaco_load_layout(&legacy_image),
                Err(HalError::InvalidCodeObject(_))
            ));

            let mock_only = build_ir_only_hsaco(target, &[meta], &payload);
            let mock_image = parse_hsaco(&mock_only).unwrap();
            assert!(!mock_image.has_machine_code());
            assert!(matches!(
                compute_hsaco_load_layout(&mock_image),
                Err(HalError::InvalidCodeObject(_))
            ));

            // A real native kernel that does nothing can legitimately consist of s_endpgm alone.
            let noop_ir = lower_ptx_to_ir(&noop_ptx, target).unwrap();
            let noop_native = compile_tier0_native(&noop_ir, target).unwrap();
            let noop = build_hsaco_with_rodata(
                target,
                &[noop_ir.kernels[0].metadata.clone()],
                Some(&noop_native.combined_rodata),
                &noop_native.combined_text,
                Some(&noop_ir.to_bytes()),
            );
            let noop_image = parse_hsaco(&noop).unwrap();
            assert_eq!(noop_native.combined_text, endpgm.to_le_bytes());
            assert!(noop_image.has_legacy_placeholder_layout());
            assert!(compute_hsaco_load_layout(&noop_image).is_ok());
        }
    }

    #[test]
    fn kfd_uapi_create_event_offsets_aql_alloc_size_and_hsaco_vaddr_layout() {
        use amda_elf::{ElfSection, HsacoImage, KernelMetadata};

        // 1. `compute_kfd_ioc_alloc_size`: `AQL_QUEUE_MEM` passes `2 * map_len` (`va_reserve_len`)
        //    so Linux `amdgpu_amdkfd_gpuvm.c` (`size >>= 1`) allocates the full `map_len` physical BO.
        let base_flags = select_kfd_alloc_flags(false, false, true);
        assert_eq!(compute_kfd_ioc_alloc_size(4096, 8192, base_flags), 4096);
        let aql_flags = base_flags | kfd::KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM;
        assert_eq!(compute_kfd_ioc_alloc_size(4096, 8192, aql_flags), 8192);
        assert_eq!(KFD_DOORBELL_PROCESS_SLICE, 8192);
        assert_eq!(AMD_QUEUE_WRITE_DISPATCH_ID_OFFSET, 64);
        assert_eq!(AMD_QUEUE_READ_DISPATCH_ID_OFFSET, 128);
        assert_eq!(AMD_QUEUE_PROPERTIES_OFFSET, 180);
        assert_eq!(AMD_QUEUE_PROPERTIES_IS_PTR64, 1 << 1);
        assert_eq!(AMD_QUEUE_PROPERTIES_ENABLE_PROFILING, 1 << 3);

        // 2. `KfdIoctlCreateEventArgs` exact `include/uapi/linux/kfd_ioctl.h` field offsets
        assert_eq!(core::mem::size_of::<KfdIoctlCreateEventArgs>(), 32);
        assert_eq!(core::mem::align_of::<KfdIoctlCreateEventArgs>(), 8);
        assert_eq!(
            core::mem::offset_of!(KfdIoctlCreateEventArgs, event_page_offset),
            0
        );
        assert_eq!(
            core::mem::offset_of!(KfdIoctlCreateEventArgs, event_trigger_data),
            8
        );
        assert_eq!(
            core::mem::offset_of!(KfdIoctlCreateEventArgs, event_type),
            12
        );
        assert_eq!(
            core::mem::offset_of!(KfdIoctlCreateEventArgs, auto_reset),
            16
        );
        assert_eq!(core::mem::offset_of!(KfdIoctlCreateEventArgs, node_id), 20);
        assert_eq!(core::mem::offset_of!(KfdIoctlCreateEventArgs, event_id), 24);
        assert_eq!(
            core::mem::offset_of!(KfdIoctlCreateEventArgs, event_slot_index),
            28
        );

        // 3. HSACO `.rodata` / `.text` virtual-address layout preservation
        let kmeta = KernelMetadata {
            name: "fused_k".to_owned(),
            symbol: "fused_k.kd".to_owned(),
            kernarg_segment_size: 16,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 256,
            args: Vec::new(),
        };
        let lld_image = HsacoImage {
            isa: IsaTarget::Gfx942,
            kernels: vec![kmeta.clone()],
            kernel_descriptors: Vec::new(),
            amda_ir_payload: None,
            sections: vec![
                ElfSection {
                    name: ".rodata".to_owned(),
                    sh_type: 1,
                    sh_flags: 0x2,
                    addr: 0x1E80,
                    offset: 0x1E80,
                    data: vec![0xAA; 128],
                },
                ElfSection {
                    name: ".text".to_owned(),
                    sh_type: 1,
                    sh_flags: 0x6,
                    addr: 0x3000,
                    offset: 0x3000,
                    data: vec![0xBF; 512],
                },
            ],
        };
        let layout = compute_hsaco_load_layout(&lld_image).expect("lld layout");
        assert!(layout.preserve_vaddr);
        assert_eq!(layout.vaddr_base, 0x1000);
        assert_eq!(layout.rodata_alloc_offset, 0x0E80);
        assert_eq!(layout.rodata_capacity, 128);
        assert_eq!(layout.text_alloc_offset, 0x2000);
        assert_eq!(
            (layout.text_alloc_offset as i64) - (layout.rodata_alloc_offset as i64),
            0x3000i64 - 0x1E80i64
        );
        assert_eq!(layout.total_size, 0x2000 + 512);

        // Unlinked / zero-`sh_addr` fallback packs `.rodata` (256B aligned) followed by `.text`
        let unlinked_image = HsacoImage {
            isa: IsaTarget::Gfx1100,
            kernels: vec![kmeta],
            kernel_descriptors: Vec::new(),
            amda_ir_payload: None,
            sections: vec![
                ElfSection {
                    name: ".rodata".to_owned(),
                    sh_type: 1,
                    sh_flags: 0x2,
                    addr: 0,
                    offset: 64,
                    data: vec![0u8; 64],
                },
                ElfSection {
                    name: ".text".to_owned(),
                    sh_type: 1,
                    sh_flags: 0x6,
                    addr: 0,
                    offset: 128,
                    data: vec![0xBF; 64],
                },
            ],
        };
        let fb_layout = compute_hsaco_load_layout(&unlinked_image).expect("fallback layout");
        assert!(!fb_layout.preserve_vaddr);
        assert_eq!(fb_layout.rodata_alloc_offset, 0);
        assert_eq!(fb_layout.text_alloc_offset, 256);
        assert_eq!(fb_layout.total_size, 256 + 64);
    }

    #[test]
    fn live_mi325x_sysfs_cwsr_ctl_stack_and_discrete_vram_regression() {
        let mi325x_props_text = "\
cpu_cores_count 0
simd_count 1216
mem_banks_count 1
simd_per_cu 4
max_waves_per_simd 8
lds_size_in_kb 64
gfx_target_version 90402
capability 746037888
drm_render_minor 129
num_xcc 8
array_count 32
simd_arrays_per_engine 1
cwsr_size 23203840
ctl_stack_size 12288
local_mem_size 0
";
        let mut props = parse_kfd_topology_properties(mi325x_props_text).expect("MI325X props");
        // On MI325X Linux 6.8 + amdgpu-dkms 7.1.3, `gpu_id` is in `nodes/1/gpu_id` and VRAM is in `mem_banks/0`.
        assert_eq!(props.gpu_id, 0);
        props.gpu_id = 43855;
        props.vram_bytes = parse_kfd_mem_bank_properties("heap_type 1\nsize_in_bytes 274542362624\n");
        assert_eq!(props.vram_bytes, 274_542_362_624);

        let info = device_info_from_kfd(0, &props).expect("MI325X DeviceInfo");
        assert!(!info.features.unified_memory);
        assert_eq!(info.features.compute_units, 304);

        let (q_sizes, per_xcc_cwsr) = kfd::compute_kfd_queue_sizes_from_props(&props);
        assert_eq!(q_sizes.ctl_stack_bytes, 12_288);
        assert_eq!(per_xcc_cwsr, 23_203_840);
        // (23203840 + 48640) * 8 = 186019840 (exact `kfd_queue.c` expected BO size)
        assert_eq!(q_sizes.ctx_save_restore_bytes, 186_019_840);
        assert_eq!(q_sizes.eop_bytes, 32_768);

        // ROCm 6.4 / Linux 6.12 omits `cwsr_size` & `ctl_stack_size` from sysfs and expects 4096B EOP:
        let mut rocm64_props = props.clone();
        rocm64_props.cwsr_size = 0;
        rocm64_props.ctl_stack_size = 0;
        let (q64, per_xcc_64) = kfd::compute_kfd_queue_sizes_from_props(&rocm64_props);
        assert_eq!(q64.ctl_stack_bytes, 12_288);
        assert_eq!(per_xcc_64, 23_203_840);
        assert_eq!(q64.ctx_save_restore_bytes, 186_019_840);
        assert_eq!(q64.eop_bytes, 4_096);
    }

    #[test]
    fn gfx1030_dtod_orders_cache_requests_before_completion() {
        for len in [8, 1064, 4096, sdma::SDMA_MAX_COPY_CHUNK_BYTES + 1] {
            let mut enc = sdma::SdmaRingEncoder::new();
            enc.push_gfx1030_dtod(0x1000, 0x800000, len);
            enc.push_hsa_signal_completion(IsaTarget::Gfx1030, 0x100, 1, None);
            let mut packets = enc.packets();
            let gcr = [17, 0, 0xc3a1_0000, 0, 0];
            assert_eq!(packets.next().unwrap(), gcr);
            for _ in 0..len.div_ceil(sdma::SDMA_MAX_COPY_CHUNK_BYTES) {
                assert_eq!(packets.next().unwrap()[0], sdma::SDMA_COPY_LINEAR_HEADER);
            }
            assert_eq!(packets.next().unwrap(), gcr);
            assert_eq!(packets.next().unwrap()[0], sdma::sdma_fence_header(IsaTarget::Gfx1030));
        }
    }

    #[test]
    fn sdma_linear_copy_two_mib_chunk_splitting_and_const_fill() {
        let mut enc = SdmaRingEncoder::new();
        enc.push_copy_linear(0x1000, 0x2000, 0);
        assert!(enc.is_empty());

        // Exact 2 MiB fits in a single 7-dword packet; 2 MiB + 1 splits into 2 packets.
        enc.push_copy_linear(0x0000_7000_0010_0000, 0x0000_7000_8020_0000, 0x20_0000);
        assert_eq!(enc.packet_count(), 1);
        assert_eq!(
            enc.packet(0).unwrap(),
            &[
                0x0000_0001,
                0x001f_ffff,
                0,
                0x0010_0000,
                0x0000_7000,
                0x8020_0000,
                0x0000_7000,
            ]
        );

        // 5 MiB + 123 bytes -> 3 linear copy chunks (2 MiB, 2 MiB, 1 MiB + 123B).
        enc.clear();
        let src_base: u64 = 0x0001_0000_0040_0000;
        let dst_base: u64 = 0x0002_0000_0800_0000;
        let tail_bytes: usize = 1024 * 1024 + 123;
        let total_len: usize = 2 * SDMA_MAX_COPY_CHUNK_BYTES + tail_bytes;
        enc.push_copy_linear(src_base, dst_base, total_len);
        assert_eq!(enc.packet_count(), 3);
        assert_eq!(enc.total_bytes(), 3 * 28);

        for chunk_idx in 0..3 {
            let expected_len = if chunk_idx < 2 {
                SDMA_MAX_COPY_CHUNK_BYTES
            } else {
                tail_bytes
            };
            let chunk_src = src_base + (chunk_idx * SDMA_MAX_COPY_CHUNK_BYTES) as u64;
            let chunk_dst = dst_base + (chunk_idx * SDMA_MAX_COPY_CHUNK_BYTES) as u64;
            assert_eq!(
                enc.packet(chunk_idx).unwrap(),
                &[
                    SDMA_COPY_LINEAR_HEADER,
                    (expected_len - 1) as u32,
                    0,
                    chunk_src as u32,
                    (chunk_src >> 32) as u32,
                    chunk_dst as u32,
                    (chunk_dst >> 32) as u32,
                ]
            );
        }

        // Constant fill: 5 dwords (20 bytes), alignment validation, and >2 MiB splitting.
        let mut fill_enc = SdmaRingEncoder::new();
        assert!(matches!(
            fill_enc.push_const_fill(0x1002, 0xdead_beef, 16, SdmaFillSize::Dword),
            Err(HalError::MemoryAccessFault { .. })
        ));
        assert!(matches!(
            fill_enc.push_const_fill(0x1000, 0xdead_beef, 18, SdmaFillSize::Dword),
            Err(HalError::MemoryAccessFault { .. })
        ));
        fill_enc
            .push_const_fill(
                0x0000_3000_0000_1000,
                0xdead_beef,
                SDMA_MAX_COPY_CHUNK_BYTES + 64,
                SdmaFillSize::Dword,
            )
            .expect("aligned dword fill");
        assert_eq!(fill_enc.packet_count(), 2);
        assert_eq!(
            fill_enc.packet(0).unwrap(),
            &[
                0x8000_000b,
                0x0000_1000,
                0x0000_3000,
                0xdead_beef,
                0x001f_ffff,
            ]
        );
        assert_eq!(
            fill_enc.packet(1).unwrap(),
            &[0x8000_000b, 0x0020_1000, 0x0000_3000, 0xdead_beef, 63]
        );
    }

    #[test]
    fn sdma_poll_regmem_fence_trap_layouts_across_cdna_and_rdna() {
        // POLL_REGMEM: 6 dwords = [0x3400_0008, addr_lo, addr_hi, value, mask, (retry << 16) | interval]
        let poll = encode_sdma_poll_mem_eq_packet(0x0000_7f00_1234_5608, 0);
        assert_eq!(
            poll,
            [
                0x3400_0008,
                0x1234_5608,
                0x0000_7f00,
                0,
                0xffff_ffff,
                0x0fff_000a,
            ]
        );

        // FENCE headers: CDNA (GFX9) = 0x5, RDNA (GFX10/11/12) = 0x0003_0005 (UC MTYPE=3)
        for cdna in [IsaTarget::Gfx908, IsaTarget::Gfx90a, IsaTarget::Gfx942] {
            assert_eq!(sdma_fence_header(cdna), 0x0000_0005);
            assert_eq!(
                encode_sdma_fence_packet(cdna, 0x0000_0100_0000_0008, 0),
                [0x0000_0005, 0x0000_0008, 0x0000_0100, 0]
            );
        }
        for rdna in [
            IsaTarget::Gfx1030,
            IsaTarget::Gfx1100,
            IsaTarget::Gfx1103,
            IsaTarget::Gfx1200,
            IsaTarget::Gfx1201,
        ] {
            assert_eq!(sdma_fence_header(rdna), 0x0003_0005);
            assert_eq!(
                encode_sdma_fence_packet(rdna, 0x0000_0100_0000_0008, 7),
                [0x0003_0005, 0x0000_0008, 0x0000_0100, 7]
            );
        }

        // TRAP: 2 dwords = [6, event_id]
        assert_eq!(encode_sdma_trap_packet(42), [6, 42]);

        // Full async DMA completion stream (POLL_REGMEM + COPY + FENCE lo/hi + mailbox FENCE + TRAP)
        let mut enc = SdmaRingEncoder::new();
        enc.push_poll_mem_eq(0x0000_0100_0000_1008, 0);
        enc.push_copy_linear(0x0000_0100_2000_0000, 0x0000_0100_3000_0000, 4096);
        enc.push_hsa_signal_completion(
            IsaTarget::Gfx942,
            0x0000_0100_0000_2008,
            0,
            Some(SdmaEventNotification {
                mailbox_gpu_va: 0x0000_0100_0000_8018,
                trigger_data: 3,
                event_id: 3,
            }),
        );
        // 1 poll (24B) + 1 copy (28B) + 3 fences (48B) + 1 trap (8B) = 108 bytes
        assert_eq!(enc.packet_count(), 6);
        assert_eq!(enc.total_bytes(), 108);
        assert_eq!(
            enc.packet(2).unwrap(),
            &[0x0000_0005, 0x0000_2008, 0x0000_0100, 0]
        );
        assert_eq!(
            enc.packet(3).unwrap(),
            &[0x0000_0005, 0x0000_200c, 0x0000_0100, 0]
        );
        assert_eq!(
            enc.packet(4).unwrap(),
            &[0x0000_0005, 0x0000_8018, 0x0000_0100, 3]
        );
        assert_eq!(enc.packet(5).unwrap(), &[6, 3]);

        // Verify KFD SDMA queue ioctl builder rules (eop = 0, cwsr = 0, ctl_stack = 0, wptr = +0, rptr = +64)
        let q_args = build_kfd_sdma_create_queue_args(43855, 0x1_0000_0000, 65_536, 0x1_0001_0000);
        assert_eq!(q_args.queue_type, kfd::KFD_IOC_QUEUE_TYPE_SDMA);
        assert_eq!(q_args.write_pointer_address, 0x1_0001_0000);
        assert_eq!(q_args.read_pointer_address, 0x1_0001_0040);
        assert_eq!(q_args.eop_buffer_address, 0);
        assert_eq!(q_args.eop_buffer_size, 0);
        assert_eq!(q_args.ctx_save_restore_address, 0);
        assert_eq!(q_args.ctx_save_restore_size, 0);
        assert_eq!(q_args.ctl_stack_size, 0);
    }

    #[test]
    fn sdma_ring_wrap_nop_padding_and_space_accounting() {
        // Space accounting with monotonic 64-bit byte offsets (including u64 wrap-around)
        assert!(sdma_ring_has_space(0, 0, 65_536));
        assert!(sdma_ring_has_space(65_532, 0, 65_536));
        assert!(!sdma_ring_has_space(65_536, 0, 65_536));
        assert!(sdma_ring_has_space(65_536, 4, 65_536));
        assert!(!sdma_ring_has_space(0, 0, 0));
        assert!(sdma_ring_has_space(
            (u64::MAX - 15).wrapping_add(28),
            u64::MAX - 15,
            64
        ));
        assert!(sdma_ring_has_space_for(0, 0, 60, 64));
        assert!(!sdma_ring_has_space_for(0, 0, 64, 64));
        assert!(sdma_ring_has_space_for(48, 32, 44, 64));

        // Case 1: 64-byte ring, cur_wptr_bytes = 48 (16 bytes = 4 dwords left at [48..64)).
        // Submitting a 28-byte COPY packet must emit a 4-dword NOP (`0x0003_0000`, 0, 0, 0) at [48..64)
        // and place the 28-byte COPY contiguously at [0..28).
        let mut enc = SdmaRingEncoder::new();
        enc.push_copy_linear(0x1000, 0x2000, 256);
        let plan = plan_sdma_ring_submission(&enc, 48, 64).expect("wrap plan");
        assert_eq!(plan.start_offset_in_ring, 48);
        assert_eq!(plan.nop_pad_dwords, 4);
        assert_eq!(plan.emitted_bytes, 16 + 28);
        assert_eq!(plan.new_wptr_bytes, 92);

        let mut ring = [0xffu8; 64];
        plan.write_to_ring(&mut ring).expect("write_to_ring");
        assert_eq!(u32::from_le_bytes(ring[48..52].try_into().unwrap()), 0x0003_0000);
        assert_eq!(u32::from_le_bytes(ring[52..56].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(ring[56..60].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(ring[60..64].try_into().unwrap()), 0);
        assert_eq!(
            u32::from_le_bytes(ring[0..4].try_into().unwrap()),
            SDMA_COPY_LINEAR_HEADER
        );
        assert_eq!(u32::from_le_bytes(ring[4..8].try_into().unwrap()), 255);
        // Untouched middle region [28..48) must remain intact!
        assert!(ring[28..48].iter().all(|&b| b == 0xff));

        let mut raw_ring = [0xffu8; 64];
        unsafe {
            plan.write_to_ring_ptr(raw_ring.as_mut_ptr(), raw_ring.len())
                .expect("write_to_ring_ptr");
        }
        assert_eq!(raw_ring, ring);

        // Case 2: Exact fit at end of ring (`cur_wptr_bytes = 36`, 28-byte COPY -> `36 + 28 == 64`):
        // zero NOP padding inserted!
        let exact_plan = plan_sdma_ring_submission(&enc, 36, 64).expect("exact end plan");
        assert_eq!(exact_plan.nop_pad_dwords, 0);
        assert_eq!(exact_plan.emitted_bytes, 28);
        assert_eq!(exact_plan.new_wptr_bytes, 64);

        // Case 3: 1-dword tail (`cur_wptr_bytes = 60`, 16-byte FENCE -> 1-dword NOP `0x0000_0000`).
        let mut fence_enc = SdmaRingEncoder::new();
        fence_enc.push_fence(IsaTarget::Gfx1100, 0x5000, 99);
        let one_dw_plan = plan_sdma_ring_submission(&fence_enc, 60, 64).expect("1-dword wrap plan");
        assert_eq!(one_dw_plan.nop_pad_dwords, 1);
        assert_eq!(one_dw_plan.emitted_bytes, 4 + 16);
        assert_eq!(one_dw_plan.new_wptr_bytes, 80);
        assert_eq!(
            u32::from_le_bytes(one_dw_plan.bytes[0..4].try_into().unwrap()),
            encode_sdma_nop_header(1).unwrap()
        );

        // Case 4: Oversized batch exceeding ring_bytes returns QueueFull.
        let mut huge = SdmaRingEncoder::new();
        huge.push_copy_linear(0x1000, 0x2000, 128);
        huge.push_copy_linear(0x2000, 0x3000, 128);
        huge.push_copy_linear(0x3000, 0x4000, 128);
        assert_eq!(
            plan_sdma_ring_submission(&huge, 0, 64),
            Err(HalError::QueueFull)
        );
    }

    #[test]
    fn mock_submit_dma_copy_signal_chaining_bounds_and_default_backend_impl() {
        let backend = MockBackend::with_isa(IsaTarget::Gfx942);

        let ptx = r#"
            .version 7.8
            .target sm_80
            .address_size 64
            .visible .entry fill_seq(.param .u64 out_ptr) {
                .reg .b32 %r<3>;
                .reg .b64 %rd<4>;
                ld.param.u64 %rd1, [out_ptr];
                cvta.to.global.u64 %rd2, %rd1;
                mov.u32 %r0, %tid.x;
                add.u32 %r1, %r0, 100;
                mul.wide.u32 %rd3, %r0, 4;
                add.u64 %rd2, %rd2, %rd3;
                st.global.u32 [%rd2], %r1;
                ret;
            }
        "#;
        let compiler = Compiler::with_cache_dir(None);
        let art = compiler.compile_ptx(ptx, IsaTarget::Gfx942).unwrap();
        let obj = backend.load_code_object(0, &art.hsaco).unwrap();
        let (khandle, kmeta) = backend.get_kernel(obj, "fill_seq").unwrap();

        let buf_a = backend.alloc_vram(0, 16, 256).unwrap();
        let buf_b = backend.alloc_vram(0, 16, 256).unwrap();
        let kernarg = backend
            .alloc_vram(0, kmeta.kernarg_segment_size as usize, 64)
            .unwrap();
        backend.copy_htod(0, kernarg, &buf_a.to_le_bytes()).unwrap();

        let pending_sig = backend.create_signal(1).unwrap();
        let dma_sig = backend.create_signal(1).unwrap();

        // Waiting on an unsatisfied upstream signal fails cleanly without mutating stats.
        assert!(matches!(
            backend.submit_dma_copy(0, buf_b, buf_a, 16, Some(pending_sig), dma_sig),
            Err(HalError::ExecutionError(_))
        ));
        assert_eq!(backend.stats().sdma_copies, 0);
        assert_eq!(backend.signal_load(dma_sig).unwrap(), 1);

        // Invalid completion signal fails before mutating memory or stats.
        assert_eq!(
            backend.submit_dma_copy(0, buf_b, buf_a, 16, None, SignalId(999_999)),
            Err(HalError::InvalidHandle("completion signal"))
        );

        // Out-of-bounds MMU check on `submit_dma_copy`.
        assert!(matches!(
            backend.submit_dma_copy(0, buf_b, buf_a, 32, None, dma_sig),
            Err(HalError::MemoryAccessFault { .. })
        ));

        // Dispatch compute kernel signaling `pending_sig`, then chain `submit_dma_copy` -> `dma_sig`.
        let queue = backend.create_queue(0, 16).unwrap();
        let pkt = KernelDispatchPacket {
            header: encode_aql_header(
                AqlPacketType::KernelDispatch,
                true,
                FenceScope::System,
                FenceScope::System,
            ),
            setup: 1,
            workgroup_size_x: 4,
            workgroup_size_y: 1,
            workgroup_size_z: 1,
            reserved0: 0,
            grid_size_x: 4,
            grid_size_y: 1,
            grid_size_z: 1,
            private_segment_size: 0,
            group_segment_size: kmeta.group_segment_fixed_size,
            kernel_object: khandle.0,
            kernarg_address: kernarg,
            reserved2: 0,
            completion_signal: pending_sig.0,
        };
        backend.submit_aql_packet(queue, &pkt.to_bytes()).unwrap();

        backend
            .submit_dma_copy(0, buf_b, buf_a, 16, Some(pending_sig), dma_sig)
            .unwrap();
        backend.signal_wait(dma_sig, 0).unwrap();

        let mut host_out = [0u8; 16];
        backend.copy_dtoh(0, &mut host_out, buf_b).unwrap();
        let words: [u32; 4] = [
            u32::from_le_bytes(host_out[0..4].try_into().unwrap()),
            u32::from_le_bytes(host_out[4..8].try_into().unwrap()),
            u32::from_le_bytes(host_out[8..12].try_into().unwrap()),
            u32::from_le_bytes(host_out[12..16].try_into().unwrap()),
        ];
        assert_eq!(words, [100, 101, 102, 103]);
        assert_eq!(backend.stats().sdma_copies, 1);
        assert_eq!(backend.stats().sdma_bytes, 16);

        let (_, kern_end) = backend.signal_timestamps_ns(pending_sig).unwrap().unwrap();
        let (dma_start, dma_end) = backend.signal_timestamps_ns(dma_sig).unwrap().unwrap();
        assert!(dma_end >= dma_start);
        assert!(dma_start >= kern_end);

        // Verify default `DeviceBackend::submit_dma_copy` trait method delegates cleanly.
        struct ForwardingBackend(MockBackend);
        impl DeviceBackend for ForwardingBackend {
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

        let fwd = ForwardingBackend(MockBackend::with_isa(IsaTarget::Gfx1100));
        let s_ptr = fwd.alloc_vram(0, 8, 256).unwrap();
        let d_ptr = fwd.alloc_vram(0, 8, 256).unwrap();
        fwd.copy_htod(0, s_ptr, &[9, 8, 7, 6, 5, 4, 3, 2]).unwrap();
        let w = fwd.create_signal(0).unwrap();
        let c = fwd.create_signal(1).unwrap();
        fwd.submit_dma_copy(0, d_ptr, s_ptr, 8, Some(w), c).unwrap();
        assert_eq!(fwd.signal_load(c).unwrap(), 0);
        let mut check = [0u8; 8];
        fwd.copy_dtoh(0, &mut check, d_ptr).unwrap();
        assert_eq!(check, [9, 8, 7, 6, 5, 4, 3, 2]);
    }

    #[test]
    fn gfx1030_scratch_descriptor() {
        let address = 0x0000_0123_4567_0000;
        let size = 32 * 1024 * 1024;
        assert_eq!(
            kfd::scratch_descriptor_for_isa(IsaTarget::Gfx1030, address, size),
            [0x4567_0000, 0x8000_0123, 0x0200_0000, 0x2181_4fac]
        );
        assert_eq!(
            kfd::scratch_descriptor_for_isa(IsaTarget::Gfx942, address, size),
            kfd::build_scratch_resource_descriptor(address, size)
        );
    }

    #[test]
    fn kfd_scratch_tmpring_and_resource_descriptor_encoding() {
        // 32 KiB/lane * 64 lanes = 2 MiB/wave:
        // On GFX942 (1024B unit): wavesize = 2048 (`0x800`), waves = 32 -> `(0x800 << 12) | 32`
        let per_wave = 32_768 * 64;
        assert_eq!(
            kfd::compute_amd_queue_tmpring_size(IsaTarget::Gfx942, 32, per_wave),
            (2048 << 12) | 32
        );
        // On GFX1100 (256B unit): wavesize = 8192 (`0x2000`), waves = 32 -> `(0x2000 << 12) | 32`
        assert_eq!(
            kfd::compute_amd_queue_tmpring_size(IsaTarget::Gfx1100, 32, per_wave),
            (8192 << 12) | 32
        );
        // Per-SE WAVES division applies only on GFX11/GFX12; GFX942 stays bit-for-bit unchanged.
        assert_eq!(
            kfd::compute_amd_queue_tmpring_size_for_se(IsaTarget::Gfx942, 32, per_wave, 8),
            kfd::compute_amd_queue_tmpring_size(IsaTarget::Gfx942, 32, per_wave)
        );
        let gfx1201_tmpring =
            kfd::compute_amd_queue_tmpring_size_for_se(IsaTarget::Gfx1201, 32, per_wave, 4);
        assert_eq!(gfx1201_tmpring & 0xFFF, 8);
        assert_eq!(gfx1201_tmpring, (8192 << 12) | 8);
        // gfx1030 shares WAVES across SEs: reserve one 1024-thread Wave32 workgroup per SE.
        assert_eq!(kfd::kfd_scratch_waves_per_xcc(IsaTarget::Gfx1030, 4), 128);
        assert_eq!(kfd::kfd_scratch_waves_per_xcc(IsaTarget::Gfx1030, 0), 32);
        // gfx1200/gfx1201 use per-SE WAVES: 64 waves/SE gives 256 total on 4-SE gfx1201 and 128 on
        // 2-SE gfx1200, paired with 4 KiB/lane (64 MiB and 32 MiB VRAM respectively).
        assert_eq!(kfd::kfd_scratch_waves_per_xcc(IsaTarget::Gfx1201, 4), 256);
        assert_eq!(kfd::kfd_scratch_waves_per_xcc(IsaTarget::Gfx1200, 2), 128);
        assert_eq!(kfd::kfd_scratch_waves_per_xcc(IsaTarget::Gfx1201, 0), 64);
        let gfx1201_waves = kfd::kfd_scratch_waves_per_xcc(IsaTarget::Gfx1201, 4);
        let gfx1201_lane =
            kfd::kfd_scratch_default_lane_bytes(IsaTarget::Gfx1201, 32 * 1024 * 1024 * 1024, false);
        assert_eq!(gfx1201_lane, 4_096);
        assert_eq!(gfx1201_waves * gfx1201_lane * 64, 64 * 1024 * 1024);
        assert_eq!(
            kfd::compute_amd_queue_tmpring_size_for_se(
                IsaTarget::Gfx1201,
                gfx1201_waves as u32,
                gfx1201_lane * 64,
                4
            ),
            (1024 << 12) | 64
        );
        assert_eq!(
            kfd::kfd_scratch_default_lane_bytes(IsaTarget::Gfx1200, 16 * 1024 * 1024 * 1024, false),
            4_096
        );
        assert_eq!(
            kfd::kfd_scratch_default_lane_bytes(IsaTarget::Gfx942, 192 * 1024 * 1024 * 1024, false),
            65_536
        );
        assert_eq!(
            kfd::kfd_scratch_default_lane_bytes(IsaTarget::Gfx942, 128 * 1024 * 1024 * 1024, true),
            65_536
        );
        assert_eq!(
            kfd::kfd_scratch_default_lane_bytes(IsaTarget::Gfx1030, 16 * 1024 * 1024 * 1024, false),
            36_864
        );
        assert_eq!(
            kfd::kfd_scratch_default_lane_bytes(IsaTarget::Gfx1101, 16 * 1024 * 1024 * 1024, false),
            36_864
        );
        assert_eq!(
            kfd::kfd_scratch_default_lane_bytes(IsaTarget::Gfx1101, 8 * 1024 * 1024 * 1024, false),
            32_768
        );
        assert_eq!(
            kfd::kfd_scratch_default_lane_bytes(IsaTarget::Gfx1151, 128 * 1024 * 1024 * 1024, true),
            8_192
        );
        assert_eq!(kfd::kfd_scratch_waves_per_xcc(IsaTarget::Gfx942, 8), 32);
        assert_eq!(kfd::kfd_scratch_waves_per_xcc(IsaTarget::Gfx1100, 6), 192);
        assert_eq!(kfd::kfd_scratch_waves_per_xcc(IsaTarget::Gfx1101, 3), 96);
        assert_eq!(kfd::kfd_scratch_waves_per_xcc(IsaTarget::Gfx1102, 2), 64);
        let rsrc = kfd::build_scratch_resource_descriptor(0x0000_0123_4567_0000, 512 * 1024 * 1024);
        assert_eq!(rsrc[0], 0x4567_0000);
        assert_eq!(rsrc[1], 0x0123 | (1u32 << 30));
        assert_eq!(rsrc[2], 512 * 1024 * 1024);
        assert_eq!(rsrc[3], 0x00EA_4FAC);
        assert_eq!(
            core::mem::size_of::<kfd::KfdIoctlSetScratchBackingVaArgs>(),
            16
        );
    }

    #[test]
    fn kfd_validate_aql_packet_scratch_bounds() {
        let mut pkt = KernelDispatchPacket {
            header: encode_aql_header(
                AqlPacketType::KernelDispatch,
                false,
                FenceScope::None,
                FenceScope::None,
            ),
            setup: 1,
            workgroup_size_x: 64,
            workgroup_size_y: 1,
            workgroup_size_z: 1,
            reserved0: 0,
            grid_size_x: 64,
            grid_size_y: 1,
            grid_size_z: 1,
            private_segment_size: 0,
            group_segment_size: 0,
            kernel_object: 0,
            kernarg_address: 0,
            reserved2: 0,
            completion_signal: 0,
        };
        assert!(kfd::validate_aql_packet_scratch(&pkt.to_bytes(), 4_096).is_ok());

        pkt.private_segment_size = 4_096;
        assert!(kfd::validate_aql_packet_scratch(&pkt.to_bytes(), 4_096).is_ok());

        pkt.private_segment_size = 4_097;
        let err = kfd::validate_aql_packet_scratch(&pkt.to_bytes(), 4_096).unwrap_err();
        let msg = err.to_string();
        assert!(matches!(err, HalError::ExecutionError(_)), "{msg}");
        assert!(msg.contains("4097"), "{msg}");
        assert!(msg.contains("4096"), "{msg}");
        assert!(msg.contains("AMDA_SCRATCH_LANE_BYTES"), "{msg}");

        // Non-dispatch packets (e.g. BarrierAnd) ignore bytes [24..28].
        let mut barrier = [0u8; 64];
        barrier[0..2].copy_from_slice(
            &encode_aql_header(
                AqlPacketType::BarrierAnd,
                true,
                FenceScope::System,
                FenceScope::System,
            )
            .to_le_bytes(),
        );
        barrier[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(kfd::validate_aql_packet_scratch(&barrier, 4_096).is_ok());
    }

    #[test]
    fn mock_userptr_zero_copy_kernel_access_and_alias_elision() {
        let backend = MockBackend::with_isa(IsaTarget::Gfx1151);
        assert_eq!(backend.devices()[0].vram_bytes, 128 * 1024 * 1024 * 1024);
        assert!(backend.devices()[0].features.unified_memory);

        let mut host_buf = [10u32, 20, 30, 40];
        let byte_len = core::mem::size_of_val(&host_buf);
        let gpu_va = backend
            .register_userptr(0, host_buf.as_mut_ptr() as *mut u8, byte_len)
            .expect("register_userptr");
        assert_eq!(gpu_va, host_buf.as_ptr() as u64);
        assert_eq!(
            backend.vram_host_ptr(0, gpu_va, byte_len),
            Some(host_buf.as_mut_ptr() as *mut u8)
        );

        // Aliased HtoD / DtoH on the exact backing host slice must elide staging copies (0 bytes).
        let host_bytes =
            unsafe { core::slice::from_raw_parts(host_buf.as_ptr() as *const u8, byte_len) };
        backend.copy_htod(0, gpu_va, host_bytes).expect("aliased htod");
        let host_bytes_mut =
            unsafe { core::slice::from_raw_parts_mut(host_buf.as_mut_ptr() as *mut u8, byte_len) };
        backend
            .copy_dtoh(0, host_bytes_mut, gpu_va)
            .expect("aliased dtoh");
        let st_before = backend.stats();
        assert_eq!(st_before.bytes_copied_htod, 0);
        assert_eq!(st_before.bytes_copied_dtoh, 0);

        // Dispatch a PTX kernel that mutates `gpu_va` in place without any HtoD/DtoH copy!
        let ptx = r#"
            .version 8.0
            .target sm_80
            .address_size 64
            .visible .entry inplace_scale(.param .u64 ptr) {
                .reg .b32 %r<4>;
                .reg .b64 %rd<4>;
                ld.param.u64 %rd0, [ptr];
                cvta.to.global.u64 %rd1, %rd0;
                mov.u32 %r0, %tid.x;
                mul.wide.u32 %rd2, %r0, 4;
                add.u64 %rd3, %rd1, %rd2;
                ld.global.u32 %r1, [%rd3];
                mul.lo.u32 %r2, %r1, 3;
                st.global.u32 [%rd3], %r2;
                ret;
            }
        "#;
        let compiler = Compiler::with_cache_dir(None);
        let art = compiler.compile_ptx(ptx, IsaTarget::Gfx1151).unwrap();
        let obj = backend.load_code_object(0, &art.hsaco).unwrap();
        let (khandle, _) = backend.get_kernel(obj, "inplace_scale").unwrap();

        let mut kernarg = gpu_va.to_le_bytes();
        let kernarg_va = backend
            .register_userptr(0, kernarg.as_mut_ptr(), kernarg.len())
            .expect("register kernarg userptr");

        let queue = backend.create_queue(0, 16).unwrap();
        let sig = backend.create_signal(1).unwrap();
        let pkt = KernelDispatchPacket {
            header: encode_aql_header(
                AqlPacketType::KernelDispatch,
                true,
                FenceScope::System,
                FenceScope::System,
            ),
            setup: 1,
            workgroup_size_x: 4,
            workgroup_size_y: 1,
            workgroup_size_z: 1,
            reserved0: 0,
            grid_size_x: 4,
            grid_size_y: 1,
            grid_size_z: 1,
            private_segment_size: 0,
            group_segment_size: 0,
            kernel_object: khandle.0,
            kernarg_address: kernarg_va,
            reserved2: 0,
            completion_signal: sig.0,
        };
        backend.submit_aql_packet(queue, &pkt.to_bytes()).unwrap();
        backend.signal_wait(sig, 0).unwrap();

        assert_eq!(host_buf, [30, 60, 90, 120]);
        let st_after = backend.stats();
        assert_eq!(st_after.bytes_copied_htod, 0);
        assert_eq!(st_after.bytes_copied_dtoh, 0);

        backend.unregister_userptr(0, kernarg_va).unwrap();
        backend.unregister_userptr(0, gpu_va).unwrap();
        assert!(backend.vram_host_ptr(0, gpu_va, byte_len).is_none());
        let mut probe = [0u8; 4];
        assert!(matches!(
            backend.copy_dtoh(0, &mut probe, gpu_va),
            Err(HalError::MemoryAccessFault { .. })
        ));
    }

    #[test]
    fn kfd_xgmi_and_pcie_io_links_and_8x_mock_p2p_topology() {
        let xgmi_props = "\
type 11
version_major 0
version_minor 0
node_from 1
node_to 2
weight 15
min_latency 0
max_latency 0
min_bandwidth 50000
max_bandwidth 448000
recommended_transfer_size 0
flags 0
";
        let link = parse_kfd_io_link_properties(xgmi_props).expect("parse xGMI io_link");
        assert!(link.is_xgmi());
        assert_eq!(link.kind_str(), "xGMI");
        assert_eq!((link.node_from, link.node_to, link.weight), (1, 2, 15));
        assert_eq!(link.max_bandwidth_mbps, 448_000);

        let pcie_props = "type 2\nnode_from 1\nnode_to 3\nweight 40\nmax_bandwidth 64000\n";
        let plink = parse_kfd_io_link_properties(pcie_props).expect("parse PCIe io_link");
        assert!(!plink.is_xgmi());
        assert_eq!(plink.kind_str(), "PCIe");

        let cluster = MockBackend::with_device_count(8, IsaTarget::Gfx942);
        assert_eq!(cluster.devices().len(), 8);
        assert!(cluster.can_access_peer(0, 7).unwrap());
        assert!(!cluster.can_access_peer(0, 0).unwrap());
        cluster.enable_peer_access(0, 7).unwrap();
        assert_eq!(
            cluster.enable_peer_access(0, 7),
            Err(HalError::PeerAccessAlreadyEnabled)
        );
        cluster.disable_peer_access(0, 7).unwrap();
        assert_eq!(
            cluster.disable_peer_access(0, 7),
            Err(HalError::PeerAccessNotEnabled)
        );
        assert_eq!(kfd::compute_kfd_vm_acquire_settle_ms(false), 15);
        assert_eq!(kfd::compute_kfd_vm_acquire_settle_ms(true), 50);
    }

    #[test]
    fn gfx1151_cwsr_fallback() {
        let gfx1151_props_text = "\
gpu_id 55151
simd_count 80
simd_per_cu 2
max_waves_per_simd 16
lds_size_in_kb 64
gfx_target_version 110501
local_mem_size 536870912
";
        let props = parse_kfd_topology_properties(gfx1151_props_text).expect("gfx1151 props");
        assert_eq!(props.cwsr_size, 0);
        assert_eq!(props.ctl_stack_size, 0);
        let (q_sizes, per_xcc_cwsr) = kfd::compute_kfd_queue_sizes_from_props(&props);
        // 40 CUs, wave_num = 40 * 32 = 1280, vgpr_per_cu = 0x60_000 -> wg_data_per_cu = 0x75_000
        // ctl_stack = align4k(40 + 1280 * 12 + 8) = 16384
        // wg_data_size = 40 * 0x75_000 = 19_169_280 -> per_xcc_cwsr = 19_185_664
        // debug_mem = align64(1280 * 32) = 40_960 -> total_cwsr = 19_226_624
        assert_eq!(q_sizes.ctl_stack_bytes, 16_384);
        assert_eq!(per_xcc_cwsr, 19_185_664);
        assert_eq!(q_sizes.ctx_save_restore_bytes, 19_226_624);
        assert_eq!(q_sizes.eop_bytes, 4_096);
    }

    #[test]
    fn watchdog_rptr_progress_tracks_advances_and_drops_removed_queues() {
        let mut prev = Vec::new();
        assert!(!kfd::watchdog_rptr_progressed(&mut prev, &[(1, 10), (2, 20)]));
        assert!(!kfd::watchdog_rptr_progressed(&mut prev, &[(1, 10), (2, 20)]));
        assert!(kfd::watchdog_rptr_progressed(&mut prev, &[(1, 10), (2, 21)]));
        assert!(!kfd::watchdog_rptr_progressed(&mut prev, &[(1, 10), (2, 21)]));
        assert!(!kfd::watchdog_rptr_progressed(&mut prev, &[(1, 10)]));
        assert_eq!(prev, vec![(1, 10)]);
    }
}
