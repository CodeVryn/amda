use amda_compiler::build_lz4_ptx_fatbin;
use amda_compiler::fatbin::FATBIN_WRAPPER_MAGIC;
use amda_cuda::{
    __cudaRegisterFatBinary, __cudaRegisterFatBinaryEnd, __cudaRegisterFunction, __cudaRegisterVar,
    __cudaUnregisterFatBinary, cuDeviceGetAttribute, cuGetProcAddress, cuInit, cuLaunchKernel,
    cuMemAddressFree, cuMemAddressReserve, cuMemCreate, cuMemGetAllocationGranularity, cuMemMap,
    cuMemRelease, cuMemSetAccess, cuMemUnmap, cuMemcpyDtoH_v2, cuMemcpyHtoD_v2,
    cuModuleGetFunction, cuModuleLoadData, cuModuleUnload, cudaDeviceCanAccessPeer,
    cudaDeviceEnablePeerAccess, cudaDeviceGetStreamPriorityRange, cudaEventCreate,
    cudaEventDestroy, cudaEventElapsedTime, cudaEventRecord, cudaEventSynchronize, cudaFree,
    cudaFreeAsync, cudaFuncGetAttributes, cudaFuncSetAttribute, cudaGetDeviceProperties,
    cudaGetDeviceProperties_v2, cudaGetSymbolAddress, cudaGetSymbolSize, cudaGraphCreate,
    cudaGraphDestroy, cudaGraphExecDestroy, cudaGraphExecUpdate, cudaGraphInstantiate,
    cudaGraphInstantiateWithFlags, cudaGraphLaunch, cudaLaunchKernel, cudaMalloc, cudaMallocAsync,
    cudaMemcpy, cudaMemcpy2D, cudaMemcpy2DAsync, cudaMemcpyAsync, cudaMemcpyFromSymbol,
    cudaMemcpyFromSymbolAsync, cudaMemcpyToSymbol, cudaMemcpyToSymbolAsync, cudaMemset,
    cudaMemsetAsync, cudaStreamBeginCapture, cudaStreamCreateWithFlags,
    cudaStreamCreateWithPriority, cudaStreamDestroy, cudaStreamEndCapture, cudaStreamIsCapturing,
    cudaStreamSynchronize, cudaStreamWaitEvent, CUdeviceptr, CUfunction, CUmemAccessDesc,
    CUmemAccess_flags, CUmemAllocationGranularity_flags, CUmemAllocationHandleType,
    CUmemAllocationProp, CUmemAllocationPropAllocFlags, CUmemAllocationType,
    CUmemGenericAllocationHandle, CUmemLocation, CUmemLocationType, CUmodule, CUresult,
    CudaDeviceProp, CudaErrorT, CudaEventT, CudaFuncAttribute, CudaFuncAttributes, CudaGraphExecT,
    CudaGraphExecUpdateResult, CudaGraphExecUpdateResultInfo, CudaGraphT,
    CudaMemcpyKind, CudaStreamCaptureMode, CudaStreamCaptureStatus, CudaStreamT, Dim3,
    FatBinCWrapper, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
};
use core::ffi::{c_char, c_int, c_void};
use std::ffi::CString;
use std::sync::Mutex;

static M2_TEST_LOCK: Mutex<()> = Mutex::new(());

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

extern "C" fn host_vec_add_capture_stub() {}
extern "C" fn host_vec_add_attr_stub() {}
static HOST_GLOBAL_SYMBOL: [u32; 8] = [0; 8];

#[cfg(target_pointer_width = "64")]
#[test]
fn cuda_device_prop_abi_layout_and_v2() {
    let _guard = M2_TEST_LOCK.lock().expect("m2 lock");
    assert_eq!(core::mem::size_of::<CudaDeviceProp>(), 1032);
    assert_eq!(core::mem::offset_of!(CudaDeviceProp, totalGlobalMem), 288);
    assert_eq!(core::mem::offset_of!(CudaDeviceProp, multiProcessorCount), 388);
    assert_eq!(core::mem::offset_of!(CudaDeviceProp, concurrentKernels), 576);
    assert_eq!(
        core::mem::offset_of!(CudaDeviceProp, maxThreadsPerMultiProcessor),
        624
    );
    assert_eq!(core::mem::offset_of!(CudaDeviceProp, memoryPoolsSupported), 744);
    assert_eq!(core::mem::offset_of!(CudaDeviceProp, reserved), 792);

    let mut prop1 = CudaDeviceProp::default();
    let mut prop2 = CudaDeviceProp::default();
    assert_eq!(cudaGetDeviceProperties(&mut prop1, 0), CudaErrorT::CudaSuccess);
    assert_eq!(cudaGetDeviceProperties_v2(&mut prop2, 0), CudaErrorT::CudaSuccess);
    assert!(prop1.totalGlobalMem > 0);
    assert!(prop1.multiProcessorCount > 0);
    assert_eq!(prop1.concurrentKernels, 1);
    assert_eq!(prop1.memoryPoolsSupported, 1);
    assert_eq!(prop1.streamPrioritiesSupported, 1);
    assert_eq!(prop1.totalGlobalMem, prop2.totalGlobalMem);
    assert_eq!(prop1.multiProcessorCount, prop2.multiProcessorCount);
    assert_eq!(prop1.sharedMemPerBlockOptin, prop2.sharedMemPerBlockOptin);
}

#[test]
fn stream_capture_and_graph_update_roundtrip() {
    let _guard = M2_TEST_LOCK.lock().expect("m2 lock");
    let fatbin = build_lz4_ptx_fatbin(VEC_ADD_PTX);
    let mut wrapper = FatBinCWrapper {
        magic: FATBIN_WRAPPER_MAGIC,
        version: 1,
        data: fatbin.as_ptr() as *const c_void,
        filename_or_fatbins: core::ptr::null(),
    };
    let fb_handle = __cudaRegisterFatBinary((&mut wrapper as *mut FatBinCWrapper) as *mut c_void);
    assert!(!fb_handle.is_null());
    __cudaRegisterFatBinaryEnd(fb_handle);
    let kname = CString::new("vector_add").unwrap();
    __cudaRegisterFunction(
        fb_handle,
        host_vec_add_capture_stub as *const c_char,
        kname.as_ptr() as *mut c_char,
        kname.as_ptr(),
        -1,
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
    );

    let (mut least_prio, mut greatest_prio) = (-99, 99);
    assert_eq!(
        cudaDeviceGetStreamPriorityRange(&mut least_prio, &mut greatest_prio),
        CudaErrorT::CudaSuccess
    );
    assert_eq!((least_prio, greatest_prio), (0, -1));

    let mut stream_flagged: CudaStreamT = core::ptr::null_mut();
    assert_eq!(
        cudaStreamCreateWithFlags(&mut stream_flagged, 1),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(cudaStreamDestroy(stream_flagged), CudaErrorT::CudaSuccess);

    let mut stream: CudaStreamT = core::ptr::null_mut();
    assert_eq!(
        cudaStreamCreateWithPriority(&mut stream, 0, -1),
        CudaErrorT::CudaSuccess
    );

    let mut cap_status = CudaStreamCaptureStatus::cudaStreamCaptureStatusActive;
    assert_eq!(
        cudaStreamIsCapturing(stream, &mut cap_status),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(cap_status, CudaStreamCaptureStatus::cudaStreamCaptureStatusNone);

    let n: u32 = 32;
    let bytes = (n as usize) * 4;
    let ha: Vec<f32> = (0..n).map(|i| i as f32 * 1.5).collect();
    let hb: Vec<f32> = (0..n).map(|i| i as f32 * 0.5 + 2.0).collect();
    let ha2: Vec<f32> = (0..n).map(|i| i as f32 * 3.0 + 1.0).collect();
    let hb2: Vec<f32> = (0..n).map(|i| -(i as f32) + 10.0).collect();
    let zeros = vec![0.0f32; n as usize];

    let (mut d_a, mut d_b, mut d_c, mut d_c_copy) = (
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
    );
    assert_eq!(cudaMalloc(&mut d_a, bytes), CudaErrorT::CudaSuccess);
    assert_eq!(cudaMalloc(&mut d_b, bytes), CudaErrorT::CudaSuccess);
    assert_eq!(cudaMalloc(&mut d_c, bytes), CudaErrorT::CudaSuccess);
    assert_eq!(cudaMalloc(&mut d_c_copy, bytes), CudaErrorT::CudaSuccess);

    assert_eq!(
        cudaMemcpy(d_a, ha.as_ptr() as *const c_void, bytes, CudaMemcpyKind::HostToDevice),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaMemcpy(d_b, hb.as_ptr() as *const c_void, bytes, CudaMemcpyKind::HostToDevice),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaMemcpy(
            d_c,
            zeros.as_ptr() as *const c_void,
            bytes,
            CudaMemcpyKind::HostToDevice
        ),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaMemcpy(
            d_c_copy,
            zeros.as_ptr() as *const c_void,
            bytes,
            CudaMemcpyKind::HostToDevice
        ),
        CudaErrorT::CudaSuccess
    );

    // Begin stream capture
    assert_eq!(
        cudaStreamBeginCapture(stream, CudaStreamCaptureMode::cudaStreamCaptureModeGlobal),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaStreamIsCapturing(stream, &mut cap_status),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(cap_status, CudaStreamCaptureStatus::cudaStreamCaptureStatusActive);

    let mut d_a_arg = d_a as u64;
    let mut d_b_arg = d_b as u64;
    let mut d_c_arg = d_c as u64;
    let mut n_arg = n;
    let mut kernel_args: [*mut c_void; 4] = [
        (&mut d_a_arg as *mut u64) as *mut c_void,
        (&mut d_b_arg as *mut u64) as *mut c_void,
        (&mut d_c_arg as *mut u64) as *mut c_void,
        (&mut n_arg as *mut u32) as *mut c_void,
    ];
    assert_eq!(
        cudaLaunchKernel(
            host_vec_add_capture_stub as *const c_void,
            Dim3 { x: 1, y: 1, z: 1 },
            Dim3 { x: n, y: 1, z: 1 },
            kernel_args.as_mut_ptr(),
            0,
            stream,
        ),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaMemcpyAsync(
            d_c_copy,
            d_c,
            bytes,
            CudaMemcpyKind::DeviceToDevice,
            stream
        ),
        CudaErrorT::CudaSuccess
    );

    // Nothing executed eagerly during capture
    let mut pre_launch = vec![99.0f32; n as usize];
    assert_eq!(
        cudaMemcpy(
            pre_launch.as_mut_ptr() as *mut c_void,
            d_c,
            bytes,
            CudaMemcpyKind::DeviceToHost
        ),
        CudaErrorT::CudaSuccess
    );
    assert!(pre_launch.iter().all(|&v| v == 0.0));

    let mut graph1: CudaGraphT = core::ptr::null_mut();
    assert_eq!(cudaStreamEndCapture(stream, &mut graph1), CudaErrorT::CudaSuccess);
    assert!(!graph1.is_null());
    assert_eq!(
        cudaStreamIsCapturing(stream, &mut cap_status),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(cap_status, CudaStreamCaptureStatus::cudaStreamCaptureStatusNone);

    let mut empty_graph: CudaGraphT = core::ptr::null_mut();
    assert_eq!(cudaGraphCreate(&mut empty_graph, 0), CudaErrorT::CudaSuccess);
    assert_eq!(cudaGraphDestroy(empty_graph), CudaErrorT::CudaSuccess);

    let mut exec1: CudaGraphExecT = core::ptr::null_mut();
    assert_eq!(
        cudaGraphInstantiate(&mut exec1, graph1, 0),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(cudaGraphExecDestroy(exec1), CudaErrorT::CudaSuccess);

    let mut graph_exec: CudaGraphExecT = core::ptr::null_mut();
    assert_eq!(
        cudaGraphInstantiateWithFlags(&mut graph_exec, graph1, 0),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(cudaGraphLaunch(graph_exec, stream), CudaErrorT::CudaSuccess);
    assert_eq!(cudaStreamSynchronize(stream), CudaErrorT::CudaSuccess);

    let mut out_c = vec![0.0f32; n as usize];
    let mut out_copy = vec![0.0f32; n as usize];
    assert_eq!(
        cudaMemcpy(
            out_c.as_mut_ptr() as *mut c_void,
            d_c,
            bytes,
            CudaMemcpyKind::DeviceToHost
        ),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaMemcpy(
            out_copy.as_mut_ptr() as *mut c_void,
            d_c_copy,
            bytes,
            CudaMemcpyKind::DeviceToHost
        ),
        CudaErrorT::CudaSuccess
    );
    for i in 0..n as usize {
        let exp = ha[i] + hb[i];
        assert!((out_c[i] - exp).abs() < 1e-5);
        assert!((out_copy[i] - exp).abs() < 1e-5);
    }

    // Update captured graph inputs and verify cudaGraphExecUpdate + null default stream capture
    assert_eq!(
        cudaMemcpy(d_a, ha2.as_ptr() as *const c_void, bytes, CudaMemcpyKind::HostToDevice),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaMemcpy(d_b, hb2.as_ptr() as *const c_void, bytes, CudaMemcpyKind::HostToDevice),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaStreamBeginCapture(
            core::ptr::null_mut(),
            CudaStreamCaptureMode::cudaStreamCaptureModeRelaxed
        ),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaLaunchKernel(
            host_vec_add_capture_stub as *const c_void,
            Dim3 { x: 1, y: 1, z: 1 },
            Dim3 { x: n, y: 1, z: 1 },
            kernel_args.as_mut_ptr(),
            0,
            core::ptr::null_mut(),
        ),
        CudaErrorT::CudaSuccess
    );
    let mut graph2: CudaGraphT = core::ptr::null_mut();
    assert_eq!(
        cudaStreamEndCapture(core::ptr::null_mut(), &mut graph2),
        CudaErrorT::CudaSuccess
    );
    let mut update_info = CudaGraphExecUpdateResultInfo {
        result: CudaGraphExecUpdateResult::cudaGraphExecUpdateError,
        errorNode: core::ptr::null_mut(),
        errorFromNode: core::ptr::null_mut(),
    };
    assert_eq!(
        cudaGraphExecUpdate(graph_exec, graph2, &mut update_info),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        update_info.result,
        CudaGraphExecUpdateResult::cudaGraphExecUpdateSuccess
    );
    assert_eq!(
        cudaGraphLaunch(graph_exec, core::ptr::null_mut()),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaMemcpy(
            out_c.as_mut_ptr() as *mut c_void,
            d_c,
            bytes,
            CudaMemcpyKind::DeviceToHost
        ),
        CudaErrorT::CudaSuccess
    );
    for i in 0..n as usize {
        let exp = ha2[i] + hb2[i];
        assert!((out_c[i] - exp).abs() < 1e-5);
    }

    // Verify cuGetProcAddress resolves newly added driver APIs
    for sym in [
        c"cuStreamCreateWithPriority",
        c"cuStreamBeginCapture",
        c"cuStreamBeginCapture_v2",
        c"cuStreamEndCapture",
        c"cuStreamIsCapturing",
        c"cuGraphExecUpdate",
        c"cuGraphExecUpdate_v2",
    ] {
        let mut pfn: *mut c_void = core::ptr::null_mut();
        assert_eq!(
            cuGetProcAddress(sym.as_ptr(), &mut pfn, 12040, 0),
            CUresult::CUDA_SUCCESS
        );
        assert!(!pfn.is_null());
    }

    assert_eq!(cudaGraphExecDestroy(graph_exec), CudaErrorT::CudaSuccess);
    assert_eq!(cudaGraphDestroy(graph1), CudaErrorT::CudaSuccess);
    assert_eq!(cudaGraphDestroy(graph2), CudaErrorT::CudaSuccess);
    assert_eq!(cudaStreamDestroy(stream), CudaErrorT::CudaSuccess);
    assert_eq!(cudaFree(d_a), CudaErrorT::CudaSuccess);
    assert_eq!(cudaFree(d_b), CudaErrorT::CudaSuccess);
    assert_eq!(cudaFree(d_c), CudaErrorT::CudaSuccess);
    assert_eq!(cudaFree(d_c_copy), CudaErrorT::CudaSuccess);
    __cudaUnregisterFatBinary(fb_handle);
}

#[test]
fn malloc_async_memcpy2d_func_attr_symbol_and_peer() {
    let _guard = M2_TEST_LOCK.lock().expect("m2 lock");
    let fatbin = build_lz4_ptx_fatbin(VEC_ADD_PTX);
    let mut wrapper = FatBinCWrapper {
        magic: FATBIN_WRAPPER_MAGIC,
        version: 1,
        data: fatbin.as_ptr() as *const c_void,
        filename_or_fatbins: core::ptr::null(),
    };
    let fb_handle = __cudaRegisterFatBinary((&mut wrapper as *mut FatBinCWrapper) as *mut c_void);
    assert!(!fb_handle.is_null());
    __cudaRegisterFatBinaryEnd(fb_handle);
    let kname = CString::new("vector_add").unwrap();
    __cudaRegisterFunction(
        fb_handle,
        host_vec_add_attr_stub as *const c_char,
        kname.as_ptr() as *mut c_char,
        kname.as_ptr(),
        -1,
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
    );
    let sym_name = CString::new("host_global_symbol").unwrap();
    let sym_bytes = core::mem::size_of_val(&HOST_GLOBAL_SYMBOL);
    __cudaRegisterVar(
        fb_handle,
        HOST_GLOBAL_SYMBOL.as_ptr() as *mut c_char,
        core::ptr::null_mut(),
        sym_name.as_ptr(),
        0,
        sym_bytes,
        0,
        1,
    );

    let mut stream: CudaStreamT = core::ptr::null_mut();
    assert_eq!(
        cudaStreamCreateWithPriority(&mut stream, 0, 0),
        CudaErrorT::CudaSuccess
    );

    // 1. cudaMallocAsync / cudaFreeAsync + cudaMemcpy2D / cudaMemcpy2DAsync
    let (rows, cols) = (4usize, 3usize);
    let width = cols * 4;
    let src_pitch = 5 * 4;
    let dev_pitch = 6 * 4;
    let dst_pitch = 5 * 4;
    let mut h_src = vec![0u32; rows * 5];
    for r in 0..rows {
        for c in 0..cols {
            h_src[r * 5 + c] = (r * 100 + c + 7) as u32;
        }
    }
    let mut d_buf_a: *mut c_void = core::ptr::null_mut();
    let mut d_buf_b: *mut c_void = core::ptr::null_mut();
    assert_eq!(
        cudaMallocAsync(&mut d_buf_a, rows * dev_pitch, stream),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaMallocAsync(&mut d_buf_b, rows * dev_pitch, stream),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaMemcpy2D(
            d_buf_a,
            dev_pitch,
            h_src.as_ptr() as *const c_void,
            src_pitch,
            width,
            rows,
            CudaMemcpyKind::HostToDevice
        ),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaMemcpy2DAsync(
            d_buf_b,
            dev_pitch,
            d_buf_a,
            dev_pitch,
            width,
            rows,
            CudaMemcpyKind::DeviceToDevice,
            stream
        ),
        CudaErrorT::CudaSuccess
    );
    let mut h_dst = vec![0xFFFF_FFFFu32; rows * 5];
    assert_eq!(
        cudaMemcpy2DAsync(
            h_dst.as_mut_ptr() as *mut c_void,
            dst_pitch,
            d_buf_b,
            dev_pitch,
            width,
            rows,
            CudaMemcpyKind::DeviceToHost,
            stream
        ),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(cudaStreamSynchronize(stream), CudaErrorT::CudaSuccess);
    for r in 0..rows {
        for c in 0..5 {
            if c < cols {
                assert_eq!(h_dst[r * 5 + c], h_src[r * 5 + c]);
            } else {
                assert_eq!(h_dst[r * 5 + c], 0xFFFF_FFFFu32);
            }
        }
    }
    assert_eq!(cudaFreeAsync(d_buf_a, stream), CudaErrorT::CudaSuccess);
    assert_eq!(cudaFreeAsync(d_buf_b, stream), CudaErrorT::CudaSuccess);

    // 2. cudaFuncGetAttributes & cudaFuncSetAttribute
    let mut fattr = CudaFuncAttributes::default();
    assert_eq!(
        cudaFuncGetAttributes(&mut fattr, host_vec_add_attr_stub as *const c_void),
        CudaErrorT::CudaSuccess
    );
    assert!(fattr.maxThreadsPerBlock >= 256);
    assert_eq!(
        cudaFuncSetAttribute(
            host_vec_add_attr_stub as *const c_void,
            CudaFuncAttribute::cudaFuncAttributeMaxDynamicSharedMemorySize,
            4096
        ),
        CudaErrorT::CudaSuccess
    );
    assert_ne!(
        cudaFuncSetAttribute(
            host_vec_add_attr_stub as *const c_void,
            CudaFuncAttribute::cudaFuncAttributeMaxDynamicSharedMemorySize,
            -1
        ),
        CudaErrorT::CudaSuccess
    );
    // Reject requests above `lds_limit - static_smem` (e.g. b13146 Q8_0 mmq-few requests 69,632 B on 64 KiB LDS).
    let mut smem_prop = CudaDeviceProp::default();
    assert_eq!(cudaGetDeviceProperties(&mut smem_prop, 0), CudaErrorT::CudaSuccess);
    assert_eq!(smem_prop.reservedSharedMemPerBlock, 0);
    let max_dyn = fattr.maxDynamicSharedSizeBytes;
    assert_eq!(
        max_dyn + fattr.sharedSizeBytes as c_int,
        smem_prop.sharedMemPerBlockOptin as c_int
    );
    assert_eq!(
        cudaFuncSetAttribute(
            host_vec_add_attr_stub as *const c_void,
            CudaFuncAttribute::cudaFuncAttributeMaxDynamicSharedMemorySize,
            max_dyn
        ),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaFuncSetAttribute(
            host_vec_add_attr_stub as *const c_void,
            CudaFuncAttribute::cudaFuncAttributeMaxDynamicSharedMemorySize,
            max_dyn + 1
        ),
        CudaErrorT::CudaErrorInvalidValue
    );
    if smem_prop.sharedMemPerBlockOptin < 69_632 {
        assert_eq!(
            cudaFuncSetAttribute(
                host_vec_add_attr_stub as *const c_void,
                CudaFuncAttribute::cudaFuncAttributeMaxDynamicSharedMemorySize,
                69_632
            ),
            CudaErrorT::CudaErrorInvalidValue
        );
    }

    // 3. Symbol APIs
    let sym_ptr = HOST_GLOBAL_SYMBOL.as_ptr() as *const c_void;
    let mut d_sym: *mut c_void = core::ptr::null_mut();
    let mut queried_size: usize = 0;
    assert_eq!(cudaGetSymbolAddress(&mut d_sym, sym_ptr), CudaErrorT::CudaSuccess);
    assert_eq!(cudaGetSymbolSize(&mut queried_size, sym_ptr), CudaErrorT::CudaSuccess);
    assert_eq!(queried_size, sym_bytes);

    let payload: [u32; 4] = [11, 22, 33, 44];
    assert_eq!(
        cudaMemcpyToSymbol(
            sym_ptr,
            payload.as_ptr() as *const c_void,
            16,
            8,
            CudaMemcpyKind::HostToDevice
        ),
        CudaErrorT::CudaSuccess
    );
    let mut readback: [u32; 8] = [99; 8];
    assert_eq!(
        cudaMemcpyFromSymbolAsync(
            readback.as_mut_ptr() as *mut c_void,
            sym_ptr,
            sym_bytes,
            0,
            CudaMemcpyKind::Default,
            stream
        ),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(readback, [0, 0, 11, 22, 33, 44, 0, 0]);
    let single_val: u32 = 777;
    assert_eq!(
        cudaMemcpyToSymbolAsync(
            sym_ptr,
            (&single_val as *const u32) as *const c_void,
            4,
            0,
            CudaMemcpyKind::Default,
            stream
        ),
        CudaErrorT::CudaSuccess
    );
    let mut first_word: u32 = 0;
    assert_eq!(
        cudaMemcpyFromSymbol(
            (&mut first_word as *mut u32) as *mut c_void,
            sym_ptr,
            4,
            0,
            CudaMemcpyKind::DeviceToHost
        ),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(first_word, 777);
    assert_ne!(
        cudaMemcpyToSymbol(
            sym_ptr,
            payload.as_ptr() as *const c_void,
            16,
            sym_bytes,
            CudaMemcpyKind::HostToDevice
        ),
        CudaErrorT::CudaSuccess
    );

    // 4. Peer access queries
    let mut can_access: c_int = -1;
    assert_eq!(
        cudaDeviceCanAccessPeer(&mut can_access, 0, 0),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(can_access, 0);
    assert_eq!(
        cudaDeviceCanAccessPeer(&mut can_access, 0, 999),
        CudaErrorT::CudaErrorInvalidDevice
    );
    assert_ne!(cudaDeviceEnablePeerAccess(0, 0), CudaErrorT::CudaSuccess);

    assert_eq!(cudaStreamDestroy(stream), CudaErrorT::CudaSuccess);
    __cudaUnregisterFatBinary(fb_handle);
}

extern "C" fn host_vec_add_rich_capture_stub() {}

#[test]
fn stream_capture_memset_memcpy_invalidation_and_event_timing() {
    let _guard = M2_TEST_LOCK.lock().expect("m2 lock");
    let fatbin = build_lz4_ptx_fatbin(VEC_ADD_PTX);
    let mut wrapper = FatBinCWrapper {
        magic: FATBIN_WRAPPER_MAGIC,
        version: 1,
        data: fatbin.as_ptr() as *const c_void,
        filename_or_fatbins: core::ptr::null(),
    };
    let fb_handle = __cudaRegisterFatBinary((&mut wrapper as *mut FatBinCWrapper) as *mut c_void);
    assert!(!fb_handle.is_null());
    __cudaRegisterFatBinaryEnd(fb_handle);
    let kname = CString::new("vector_add").unwrap();
    __cudaRegisterFunction(
        fb_handle,
        host_vec_add_rich_capture_stub as *const c_char,
        kname.as_ptr() as *mut c_char,
        kname.as_ptr(),
        -1,
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
    );

    let mut stream: CudaStreamT = core::ptr::null_mut();
    assert_eq!(
        cudaStreamCreateWithPriority(&mut stream, 0, 0),
        CudaErrorT::CudaSuccess
    );

    let n: u32 = 64;
    let bytes = (n as usize) * 4;
    let (mut d_a, mut d_b, mut d_c, mut d_c_copy) = (
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
    );
    assert_eq!(cudaMalloc(&mut d_a, bytes), CudaErrorT::CudaSuccess);
    assert_eq!(cudaMalloc(&mut d_b, bytes), CudaErrorT::CudaSuccess);
    assert_eq!(cudaMalloc(&mut d_c, bytes), CudaErrorT::CudaSuccess);
    assert_eq!(cudaMalloc(&mut d_c_copy, bytes), CudaErrorT::CudaSuccess);

    // Pre-fill d_a with non-zero pattern (0x7F) to prove cudaMemsetAsync(0) does NOT run eagerly!
    assert_eq!(cudaMemset(d_a, 0x7F, bytes), CudaErrorT::CudaSuccess);
    assert_eq!(cudaMemset(d_c, 0xAB, bytes), CudaErrorT::CudaSuccess);
    assert_eq!(cudaMemset(d_c_copy, 0xCD, bytes), CudaErrorT::CudaSuccess);

    let hb: Vec<f32> = (0..n).map(|i| (i as f32) * 2.25 + 1.0).collect();
    let mut h_out = vec![-1.0f32; n as usize];

    let mut cap_ev: CudaEventT = core::ptr::null_mut();
    assert_eq!(cudaEventCreate(&mut cap_ev), CudaErrorT::CudaSuccess);

    // 1. Capture: MemsetAsync(d_a=0) + MemcpyAsync(H2D d_b) + EventRecord/StreamWaitEvent
    //             + Kernel(vector_add -> d_c) + MemcpyAsync(D2D d_c_copy <- d_c) + MemcpyAsync(D2H h_out <- d_c_copy)
    assert_eq!(
        cudaStreamBeginCapture(stream, CudaStreamCaptureMode::cudaStreamCaptureModeGlobal),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaMemsetAsync(d_a, 0, bytes, stream),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaMemcpyAsync(
            d_b,
            hb.as_ptr() as *const c_void,
            bytes,
            CudaMemcpyKind::HostToDevice,
            stream
        ),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(cudaEventRecord(cap_ev, stream), CudaErrorT::CudaSuccess);
    assert_eq!(
        cudaStreamWaitEvent(stream, cap_ev, 0),
        CudaErrorT::CudaSuccess
    );

    let mut d_a_arg = d_a as u64;
    let mut d_b_arg = d_b as u64;
    let mut d_c_arg = d_c as u64;
    let mut n_arg = n;
    let mut kernel_args: [*mut c_void; 4] = [
        (&mut d_a_arg as *mut u64) as *mut c_void,
        (&mut d_b_arg as *mut u64) as *mut c_void,
        (&mut d_c_arg as *mut u64) as *mut c_void,
        (&mut n_arg as *mut u32) as *mut c_void,
    ];
    assert_eq!(
        cudaLaunchKernel(
            host_vec_add_rich_capture_stub as *const c_void,
            Dim3 { x: 1, y: 1, z: 1 },
            Dim3 { x: n, y: 1, z: 1 },
            kernel_args.as_mut_ptr(),
            0,
            stream,
        ),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaMemcpyAsync(
            d_c_copy,
            d_c,
            bytes,
            CudaMemcpyKind::DeviceToDevice,
            stream
        ),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaMemcpyAsync(
            h_out.as_mut_ptr() as *mut c_void,
            d_c_copy,
            bytes,
            CudaMemcpyKind::DeviceToHost,
            stream
        ),
        CudaErrorT::CudaSuccess
    );

    // Verify nothing executed eagerly during capture!
    let mut pre_a = vec![0u8; bytes];
    assert_eq!(
        cudaMemcpy(
            pre_a.as_mut_ptr() as *mut c_void,
            d_a,
            bytes,
            CudaMemcpyKind::DeviceToHost
        ),
        CudaErrorT::CudaSuccess
    );
    assert!(pre_a.iter().all(|&b| b == 0x7F));
    assert!(h_out.iter().all(|&v| v == -1.0));

    let mut graph: CudaGraphT = core::ptr::null_mut();
    assert_eq!(
        cudaStreamEndCapture(stream, &mut graph),
        CudaErrorT::CudaSuccess
    );
    assert!(!graph.is_null());

    let mut graph_exec: CudaGraphExecT = core::ptr::null_mut();
    assert_eq!(
        cudaGraphInstantiateWithFlags(&mut graph_exec, graph, 0),
        CudaErrorT::CudaSuccess
    );

    // 2. Event readiness & timing around graph replay
    let mut ev_start: CudaEventT = core::ptr::null_mut();
    let mut ev_end: CudaEventT = core::ptr::null_mut();
    assert_eq!(cudaEventCreate(&mut ev_start), CudaErrorT::CudaSuccess);
    assert_eq!(cudaEventCreate(&mut ev_end), CudaErrorT::CudaSuccess);

    // Unrecorded events are not ready for elapsed time
    let mut elapsed_ms: f32 = -1.0;
    assert_eq!(
        cudaEventElapsedTime(&mut elapsed_ms, ev_start, ev_end),
        CudaErrorT::CudaErrorNotReady
    );

    assert_eq!(cudaEventRecord(ev_start, stream), CudaErrorT::CudaSuccess);
    assert_eq!(cudaGraphLaunch(graph_exec, stream), CudaErrorT::CudaSuccess);
    assert_eq!(cudaEventRecord(ev_end, stream), CudaErrorT::CudaSuccess);
    assert_eq!(cudaEventSynchronize(ev_end), CudaErrorT::CudaSuccess);
    assert_eq!(
        cudaEventElapsedTime(&mut elapsed_ms, ev_start, ev_end),
        CudaErrorT::CudaSuccess
    );
    assert!(elapsed_ms >= 0.0, "elapsed_ms={elapsed_ms}");

    for i in 0..n as usize {
        assert!((h_out[i] - hb[i]).abs() < 1e-5, "idx {i}: got {}, exp {}", h_out[i], hb[i]);
    }

    // 3. Synchronizing an actively capturing stream invalidates capture with code 900
    assert_eq!(
        cudaStreamBeginCapture(stream, CudaStreamCaptureMode::cudaStreamCaptureModeGlobal),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaStreamSynchronize(stream),
        CudaErrorT::CudaErrorStreamCaptureUnsupported
    );
    let mut status = CudaStreamCaptureStatus::cudaStreamCaptureStatusNone;
    assert_eq!(
        cudaStreamIsCapturing(stream, &mut status),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        status,
        CudaStreamCaptureStatus::cudaStreamCaptureStatusInvalidated
    );
    let mut bad_graph: CudaGraphT = 1usize as CudaGraphT;
    assert_eq!(
        cudaStreamEndCapture(stream, &mut bad_graph),
        CudaErrorT::CudaErrorStreamCaptureInvalidated
    );
    assert!(bad_graph.is_null());
    assert_eq!(
        cudaStreamIsCapturing(stream, &mut status),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(status, CudaStreamCaptureStatus::cudaStreamCaptureStatusNone);

    assert_eq!(cudaEventDestroy(cap_ev), CudaErrorT::CudaSuccess);
    assert_eq!(cudaEventDestroy(ev_start), CudaErrorT::CudaSuccess);
    assert_eq!(cudaEventDestroy(ev_end), CudaErrorT::CudaSuccess);
    assert_eq!(cudaGraphExecDestroy(graph_exec), CudaErrorT::CudaSuccess);
    assert_eq!(cudaGraphDestroy(graph), CudaErrorT::CudaSuccess);
    assert_eq!(cudaStreamDestroy(stream), CudaErrorT::CudaSuccess);
    assert_eq!(cudaFree(d_a), CudaErrorT::CudaSuccess);
    assert_eq!(cudaFree(d_b), CudaErrorT::CudaSuccess);
    assert_eq!(cudaFree(d_c), CudaErrorT::CudaSuccess);
    assert_eq!(cudaFree(d_c_copy), CudaErrorT::CudaSuccess);
    __cudaUnregisterFatBinary(fb_handle);
}

#[test]
fn driver_vmm_reserve_map_access_kernel_and_teardown() {
    let _guard = M2_TEST_LOCK.lock().expect("m2 lock");
    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    assert_eq!(amda_cuda::cudaSetDevice(0), CudaErrorT::CudaSuccess);

    let mut vmm_supported: c_int = 0;
    assert_eq!(
        cuDeviceGetAttribute(
            &mut vmm_supported,
            CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
            0
        ),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(vmm_supported, 1);

    let prop = CUmemAllocationProp {
        type_: CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED,
        requestedHandleTypes: CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_NONE,
        location: CUmemLocation {
            type_: CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
            id: 0,
        },
        win32HandleMetaData: core::ptr::null_mut(),
        allocFlags: CUmemAllocationPropAllocFlags::default(),
    };

    let mut gran: usize = 0;
    assert_eq!(
        cuMemGetAllocationGranularity(
            &mut gran,
            &prop,
            CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM
        ),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(gran, 65_536);

    // Reserve 2 * 64 KiB = 128 KiB contiguous VA pool
    let reserve_size = 2 * gran;
    let mut va_base: CUdeviceptr = 0;
    assert_eq!(
        cuMemAddressReserve(&mut va_base, reserve_size, gran, 0, 0),
        CUresult::CUDA_SUCCESS
    );
    assert_ne!(va_base, 0);
    assert_eq!(va_base % (gran as u64), 0);

    // Create two 64 KiB physical handles and map them into [va_base..va_base+64K) and [va_base+64K..va_base+128K)
    let mut h0: CUmemGenericAllocationHandle = 0;
    let mut h1: CUmemGenericAllocationHandle = 0;
    assert_eq!(cuMemCreate(&mut h0, gran, &prop, 0), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemCreate(&mut h1, gran, &prop, 0), CUresult::CUDA_SUCCESS);

    // Unaligned map must fail with INVALID_VALUE
    assert_eq!(
        cuMemMap(va_base + 4096, gran, 0, h0, 0),
        CUresult::CUDA_ERROR_INVALID_VALUE
    );

    assert_eq!(cuMemMap(va_base, gran, 0, h0, 0), CUresult::CUDA_SUCCESS);
    // Overlapping map must fail with INVALID_VALUE
    assert_eq!(
        cuMemMap(va_base, gran, 0, h1, 0),
        CUresult::CUDA_ERROR_INVALID_VALUE
    );
    assert_eq!(
        cuMemMap(va_base + gran as u64, gran, 0, h1, 0),
        CUresult::CUDA_SUCCESS
    );

    let access_desc = CUmemAccessDesc {
        location: CUmemLocation {
            type_: CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
            id: 0,
        },
        flags: CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
    };
    assert_eq!(
        cuMemSetAccess(va_base, reserve_size, &access_desc, 1),
        CUresult::CUDA_SUCCESS
    );

    // Execute vector_add directly on mapped VMM device pointers spanning both physical chunks!
    let ptx_nul = format!("{VEC_ADD_PTX}\0");
    let mut hmod: CUmodule = core::ptr::null_mut();
    assert_eq!(
        cuModuleLoadData(&mut hmod, ptx_nul.as_ptr() as *const c_void),
        CUresult::CUDA_SUCCESS
    );
    let mut hfunc: CUfunction = core::ptr::null_mut();
    assert_eq!(
        cuModuleGetFunction(&mut hfunc, hmod, c"vector_add".as_ptr()),
        CUresult::CUDA_SUCCESS
    );

    let n: u32 = 256;
    let byte_len = (n as usize) * 4;
    let mut ptr_a: CUdeviceptr = va_base;
    let mut ptr_b: CUdeviceptr = va_base + 4096;
    let mut ptr_c: CUdeviceptr = va_base + gran as u64;
    let ha: Vec<f32> = (0..n).map(|i| (i as f32) * 1.25).collect();
    let hb: Vec<f32> = (0..n).map(|i| (i as f32) * 2.75 + 3.0).collect();
    let mut hc = vec![0.0f32; n as usize];

    assert_eq!(
        cuMemcpyHtoD_v2(ptr_a, ha.as_ptr() as *const c_void, byte_len),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuMemcpyHtoD_v2(ptr_b, hb.as_ptr() as *const c_void, byte_len),
        CUresult::CUDA_SUCCESS
    );

    let mut arg_n = n;
    let mut params: [*mut c_void; 4] = [
        (&mut ptr_a as *mut CUdeviceptr) as *mut c_void,
        (&mut ptr_b as *mut CUdeviceptr) as *mut c_void,
        (&mut ptr_c as *mut CUdeviceptr) as *mut c_void,
        (&mut arg_n as *mut u32) as *mut c_void,
    ];
    assert_eq!(
        cuLaunchKernel(
            hfunc,
            2,
            1,
            1,
            128,
            1,
            1,
            0,
            core::ptr::null_mut(),
            params.as_mut_ptr(),
            core::ptr::null_mut()
        ),
        CUresult::CUDA_SUCCESS
    );

    assert_eq!(
        cuMemcpyDtoH_v2(hc.as_mut_ptr() as *mut c_void, ptr_c, byte_len),
        CUresult::CUDA_SUCCESS
    );
    for i in 0..n as usize {
        let exp = ha[i] + hb[i];
        assert!((hc[i] - exp).abs() < 1e-5, "idx {i}: got {}, exp {exp}", hc[i]);
    }

    // Freeing VA while still mapped must fail cleanly
    assert_eq!(
        cuMemAddressFree(va_base, reserve_size),
        CUresult::CUDA_ERROR_INVALID_VALUE
    );

    // Unmap, release physical handles, and free VA space
    assert_eq!(cuMemUnmap(va_base, reserve_size), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemRelease(h0), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemRelease(h1), CUresult::CUDA_SUCCESS);
    assert_eq!(
        cuMemAddressFree(va_base, reserve_size),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(cuModuleUnload(hmod), CUresult::CUDA_SUCCESS);

    // Dynamic symbol lookup for VMM & async memset/memcpy APIs
    for sym in [
        c"cuMemAddressReserve",
        c"cuMemAddressFree",
        c"cuMemCreate",
        c"cuMemRelease",
        c"cuMemMap",
        c"cuMemUnmap",
        c"cuMemSetAccess",
        c"cuMemGetAllocationGranularity",
        c"cuMemsetD8Async",
        c"cuMemsetD32Async",
        c"cuMemcpyAsync",
        c"cuMemAllocAsync",
        c"cuMemFreeAsync",
        c"cuGraphInstantiateWithFlags",
    ] {
        let mut pfn: *mut c_void = core::ptr::null_mut();
        assert_eq!(
            cuGetProcAddress(sym.as_ptr(), &mut pfn, 12040, 0),
            CUresult::CUDA_SUCCESS
        );
        assert!(!pfn.is_null());
    }
}

static HOST_UNREG_SYMBOL: [u32; 4] = [0; 4];

#[test]
fn sprint2_captured_malloc_live_h2d_extra_launch_vmm_remap_and_sync_invalidation() {
    use amda_cuda::{
        cuCtxGetCurrent, cuCtxSetCurrent, cuCtxSynchronize, cuEventCreate, cuEventDestroy_v2,
        cuEventElapsedTime, cuEventRecord, cuGraphDestroy, cuGraphExecDestroy,
        cuGraphInstantiateWithFlags, cuGraphLaunch, cuMemFree_v2, cuMemsetD32Async,
        cuStreamBeginCapture_v2, cuStreamEndCapture, cudaDeviceSynchronize,
        cudaEventCreateWithFlags, cudaEventDisableTiming, CUevent, CUgraph, CUgraphExec, CUstream,
        CUstreamCaptureMode, CU_EVENT_DISABLE_TIMING, CU_LAUNCH_PARAM_BUFFER_POINTER,
        CU_LAUNCH_PARAM_BUFFER_SIZE, CU_LAUNCH_PARAM_END,
    };

    let _guard = M2_TEST_LOCK.lock().expect("m2 lock");
    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    assert_eq!(amda_cuda::cudaSetDevice(0), CudaErrorT::CudaSuccess);

    let ptx_nul = format!("{VEC_ADD_PTX}\0");
    let mut hmod: CUmodule = core::ptr::null_mut();
    assert_eq!(
        cuModuleLoadData(&mut hmod, ptx_nul.as_ptr() as *const c_void),
        CUresult::CUDA_SUCCESS
    );
    let mut hfunc: CUfunction = core::ptr::null_mut();
    assert_eq!(
        cuModuleGetFunction(&mut hfunc, hmod, c"vector_add".as_ptr()),
        CUresult::CUDA_SUCCESS
    );

    let mut stream: CudaStreamT = core::ptr::null_mut();
    assert_eq!(
        cudaStreamCreateWithPriority(&mut stream, 0, 0),
        CudaErrorT::CudaSuccess
    );

    // 1. Captured cudaMallocAsync/cudaFreeAsync + live H2D + MemsetD32 + MemcpyHtoH + extra launch params
    let n: u32 = 32;
    let bytes = (n as usize) * 4;
    let mut h_in = vec![2.5f32; n as usize];
    let mut h_out = vec![0.0f32; n as usize];
    let h_stage_src: [u32; 4] = [10, 20, 30, 40];
    let mut h_stage_dst: [u32; 4] = [0; 4];

    assert_eq!(
        cudaStreamBeginCapture(stream, CudaStreamCaptureMode::cudaStreamCaptureModeGlobal),
        CudaErrorT::CudaSuccess
    );

    let (mut d_a, mut d_b, mut d_c) = (
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
    );
    assert_eq!(
        cudaMallocAsync(&mut d_a, bytes, stream),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaMallocAsync(&mut d_b, bytes, stream),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaMallocAsync(&mut d_c, bytes, stream),
        CudaErrorT::CudaSuccess
    );
    assert_ne!(d_a, d_b);
    assert_ne!(d_b, d_c);

    // Set d_a = 1.0f32 (0x3F80_0000) via captured MemsetD32
    assert_eq!(
        cuMemsetD32Async(d_a as CUdeviceptr, 0x3F80_0000, n as usize, stream as CUstream),
        CUresult::CUDA_SUCCESS
    );
    // Live H2D copy of h_in -> d_b (must re-read h_in on every replay!)
    assert_eq!(
        cudaMemcpyAsync(
            d_b,
            h_in.as_ptr() as *const c_void,
            bytes,
            CudaMemcpyKind::HostToDevice,
            stream
        ),
        CudaErrorT::CudaSuccess
    );
    // Launch vector_add using CU_LAUNCH_PARAM_BUFFER_POINTER (`extra`) inside capture!
    #[repr(C)]
    struct VecAddPackedArgs {
        a: u64,
        b: u64,
        c: u64,
        n: u32,
    }
    let packed = VecAddPackedArgs {
        a: d_a as u64,
        b: d_b as u64,
        c: d_c as u64,
        n,
    };
    let mut packed_size = core::mem::size_of::<VecAddPackedArgs>();
    let mut extra_cfg: [*mut c_void; 5] = [
        CU_LAUNCH_PARAM_BUFFER_POINTER,
        (&packed as *const VecAddPackedArgs) as *mut c_void,
        CU_LAUNCH_PARAM_BUFFER_SIZE,
        (&mut packed_size as *mut usize) as *mut c_void,
        CU_LAUNCH_PARAM_END,
    ];
    assert_eq!(
        cuLaunchKernel(
            hfunc,
            1,
            1,
            1,
            n,
            1,
            1,
            0,
            stream as CUstream,
            core::ptr::null_mut(),
            extra_cfg.as_mut_ptr(),
        ),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cudaMemcpyAsync(
            h_out.as_mut_ptr() as *mut c_void,
            d_c,
            bytes,
            CudaMemcpyKind::DeviceToHost,
            stream
        ),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaMemcpyAsync(
            h_stage_dst.as_mut_ptr() as *mut c_void,
            h_stage_src.as_ptr() as *const c_void,
            16,
            CudaMemcpyKind::HostToHost,
            stream
        ),
        CudaErrorT::CudaSuccess
    );
    // Captured H2H must NOT have run eagerly!
    assert_eq!(h_stage_dst, [0; 4]);

    // Captured cudaFreeAsync must defer freeing until graph/exec drop!
    assert_eq!(cudaFreeAsync(d_a, stream), CudaErrorT::CudaSuccess);
    assert_eq!(cudaFreeAsync(d_b, stream), CudaErrorT::CudaSuccess);
    assert_eq!(cudaFreeAsync(d_c, stream), CudaErrorT::CudaSuccess);

    let mut raw_graph: CUgraph = core::ptr::null_mut();
    assert_eq!(
        cuStreamEndCapture(stream as CUstream, &mut raw_graph),
        CUresult::CUDA_SUCCESS
    );
    let mut raw_exec: CUgraphExec = core::ptr::null_mut();
    assert_eq!(
        cuGraphInstantiateWithFlags(&mut raw_exec, raw_graph, 0),
        CUresult::CUDA_SUCCESS
    );
    // Destroy template CUgraph BEFORE launching CUgraphExec to prove captured_allocs stay alive!
    assert_eq!(cuGraphDestroy(raw_graph), CUresult::CUDA_SUCCESS);

    // Replay #1: h_in = 2.5 -> d_c = 1.0 + 2.5 = 3.5
    assert_eq!(
        cuGraphLaunch(raw_exec, stream as CUstream),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(cudaStreamSynchronize(stream), CudaErrorT::CudaSuccess);
    assert!(h_out.iter().all(|&v| (v - 3.5).abs() < 1e-5));
    assert_eq!(h_stage_dst, [10, 20, 30, 40]);

    // Mutate live host buffer h_in = 6.25 -> Replay #2 must read updated h_in (1.0 + 6.25 = 7.25)!
    h_in.fill(6.25);
    assert_eq!(
        cuGraphLaunch(raw_exec, stream as CUstream),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(cudaStreamSynchronize(stream), CudaErrorT::CudaSuccess);
    assert!(h_out.iter().all(|&v| (v - 7.25).abs() < 1e-5));

    assert_eq!(cuGraphExecDestroy(raw_exec), CUresult::CUDA_SUCCESS);

    // 2. cudaDeviceSynchronize and GLOBAL-mode cuCtxSynchronize invalidate active captures + zero-size cudaMemcpy2DAsync
    assert_eq!(
        cudaStreamBeginCapture(stream, CudaStreamCaptureMode::cudaStreamCaptureModeRelaxed),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaDeviceSynchronize(),
        CudaErrorT::CudaErrorStreamCaptureUnsupported
    );
    assert_eq!(
        cudaMemcpy2DAsync(
            core::ptr::null_mut(),
            0,
            core::ptr::null(),
            0,
            0,
            0,
            CudaMemcpyKind::DeviceToDevice,
            stream
        ),
        CudaErrorT::CudaErrorStreamCaptureInvalidated
    );
    let mut aborted_graph: CudaGraphT = core::ptr::null_mut();
    assert_eq!(
        cudaStreamEndCapture(stream, &mut aborted_graph),
        CudaErrorT::CudaErrorStreamCaptureInvalidated
    );

    assert_eq!(
        cuStreamBeginCapture_v2(
            stream as CUstream,
            CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_GLOBAL
        ),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuCtxSynchronize(),
        CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED
    );
    let mut aborted_cu_graph: CUgraph = core::ptr::null_mut();
    assert_eq!(
        cuStreamEndCapture(stream as CUstream, &mut aborted_cu_graph),
        CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED
    );

    // 3. CU_EVENT_DISABLE_TIMING / cudaEventDisableTiming returns INVALID_HANDLE (400)
    let mut ev_no_time: CUevent = core::ptr::null_mut();
    let mut ev_timed: CUevent = core::ptr::null_mut();
    assert_eq!(
        cuEventCreate(&mut ev_no_time, CU_EVENT_DISABLE_TIMING),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(cuEventCreate(&mut ev_timed, 0), CUresult::CUDA_SUCCESS);
    assert_eq!(
        cuEventRecord(ev_no_time, stream as CUstream),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuEventRecord(ev_timed, stream as CUstream),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(cudaStreamSynchronize(stream), CudaErrorT::CudaSuccess);
    let mut ms: f32 = 0.0;
    assert_eq!(
        cuEventElapsedTime(&mut ms, ev_no_time, ev_timed),
        CUresult::CUDA_ERROR_INVALID_HANDLE
    );
    let mut rt_ev_no_time: CudaEventT = core::ptr::null_mut();
    assert_eq!(
        cudaEventCreateWithFlags(&mut rt_ev_no_time, cudaEventDisableTiming),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(cudaEventRecord(rt_ev_no_time, stream), CudaErrorT::CudaSuccess);
    assert_eq!(
        cudaEventElapsedTime(&mut ms, rt_ev_no_time, ev_timed as CudaEventT),
        CudaErrorT::CudaErrorInvalidResourceHandle
    );
    assert_eq!(cudaEventDestroy(rt_ev_no_time), CudaErrorT::CudaSuccess);
    assert_eq!(cuEventDestroy_v2(ev_no_time), CUresult::CUDA_SUCCESS);
    assert_eq!(cuEventDestroy_v2(ev_timed), CUresult::CUDA_SUCCESS);

    // 4. VMM safety (cuMemFree rejects VMM VA, huge reserve returns OOM) & stateful cuMemUnmap -> cuMemMap
    let gran = 65_536usize;
    let prop = CUmemAllocationProp {
        type_: CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED,
        requestedHandleTypes: CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_NONE,
        location: CUmemLocation {
            type_: CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
            id: 0,
        },
        win32HandleMetaData: core::ptr::null_mut(),
        allocFlags: CUmemAllocationPropAllocFlags::default(),
    };
    let mut huge_va: CUdeviceptr = 0;
    assert_eq!(
        cuMemAddressReserve(&mut huge_va, 1usize << 40, gran, 0, 0),
        CUresult::CUDA_ERROR_OUT_OF_MEMORY
    );

    let mut va1: CUdeviceptr = 0;
    let mut va2: CUdeviceptr = 0;
    assert_eq!(
        cuMemAddressReserve(&mut va1, gran, gran, 0, 0),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuMemAddressReserve(&mut va2, 2 * gran, gran, 0, 0),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(cuMemFree_v2(va1), CUresult::CUDA_ERROR_INVALID_VALUE);

    let mut phys_h: CUmemGenericAllocationHandle = 0;
    assert_eq!(cuMemCreate(&mut phys_h, gran, &prop, 0), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemMap(va1, gran, 0, phys_h, 0), CUresult::CUDA_SUCCESS);
    let access_desc = CUmemAccessDesc {
        location: CUmemLocation {
            type_: CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
            id: 0,
        },
        flags: CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
    };
    assert_eq!(cuMemSetAccess(va1, gran, &access_desc, 1), CUresult::CUDA_SUCCESS);

    let remap_payload: [u32; 8] = [101, 202, 303, 404, 505, 606, 707, 808];
    assert_eq!(
        cuMemcpyHtoD_v2(va1, remap_payload.as_ptr() as *const c_void, 32),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(cuMemUnmap(va1, gran), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemAddressFree(va1, gran), CUresult::CUDA_SUCCESS);

    // Remap phys_h at va2 + gran and verify snapshotted contents were restored!
    assert_eq!(
        cuMemMap(va2 + gran as u64, gran, 0, phys_h, 0),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuMemSetAccess(va2 + gran as u64, gran, &access_desc, 1),
        CUresult::CUDA_SUCCESS
    );
    let mut remap_readback = [0u32; 8];
    assert_eq!(
        cuMemcpyDtoH_v2(
            remap_readback.as_mut_ptr() as *mut c_void,
            va2 + gran as u64,
            32
        ),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(remap_readback, remap_payload);

    assert_eq!(cuMemUnmap(va2 + gran as u64, gran), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemRelease(phys_h), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemAddressFree(va2, 2 * gran), CUresult::CUDA_SUCCESS);

    // 5. __cudaUnregisterFatBinary frees symbol VRAM on its owning Context even when current ctx is null!
    let fatbin = build_lz4_ptx_fatbin(VEC_ADD_PTX);
    let mut wrapper = FatBinCWrapper {
        magic: FATBIN_WRAPPER_MAGIC,
        version: 1,
        data: fatbin.as_ptr() as *const c_void,
        filename_or_fatbins: core::ptr::null(),
    };
    let fb_handle = __cudaRegisterFatBinary((&mut wrapper as *mut FatBinCWrapper) as *mut c_void);
    assert!(!fb_handle.is_null());
    __cudaRegisterFatBinaryEnd(fb_handle);
    let sym_c = CString::new("host_unreg_symbol").unwrap();
    __cudaRegisterVar(
        fb_handle,
        HOST_UNREG_SYMBOL.as_ptr() as *mut c_char,
        core::ptr::null_mut(),
        sym_c.as_ptr(),
        0,
        core::mem::size_of_val(&HOST_UNREG_SYMBOL),
        0,
        1,
    );
    let mut sym_dev_ptr: *mut c_void = core::ptr::null_mut();
    assert_eq!(
        cudaGetSymbolAddress(&mut sym_dev_ptr, HOST_UNREG_SYMBOL.as_ptr() as *const c_void),
        CudaErrorT::CudaSuccess
    );
    assert!(!sym_dev_ptr.is_null());

    let mut saved_ctx = core::ptr::null_mut();
    assert_eq!(cuCtxGetCurrent(&mut saved_ctx), CUresult::CUDA_SUCCESS);
    assert_eq!(cuCtxSetCurrent(core::ptr::null_mut()), CUresult::CUDA_SUCCESS);
    __cudaUnregisterFatBinary(fb_handle);
    assert_eq!(cuCtxSetCurrent(saved_ctx), CUresult::CUDA_SUCCESS);
    // Symbol VRAM must already be freed on saved_ctx, so freeing it again returns INVALID_HANDLE/VALUE!
    assert_ne!(cuMemFree_v2(sym_dev_ptr as CUdeviceptr), CUresult::CUDA_SUCCESS);

    assert_eq!(cudaStreamDestroy(stream), CudaErrorT::CudaSuccess);
    assert_eq!(cuModuleUnload(hmod), CUresult::CUDA_SUCCESS);
}
