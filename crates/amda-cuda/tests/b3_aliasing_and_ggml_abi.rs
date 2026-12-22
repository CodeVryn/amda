use amda_cuda::{
    cuCtxGetApiVersion, cuCtxGetDevice, cuCtxGetLimit, cuCtxGetStreamPriorityRange, cuCtxSetLimit,
    cuDeviceGetAttribute, cuDeviceGetByPCIBusId, cuDeviceGetPCIBusId, cuDeviceGetProperties,
    cuDeviceGetUuid, cuDeviceGetUuid_v2, cuFuncGetAttribute, cuFuncSetAttribute, cuGetErrorName,
    cuGetErrorString, cuGetProcAddress_v2, cuInit, cuLaunchKernel, cuModuleGetFunction,
    cuModuleLoadData, cuModuleUnload, cuOccupancyMaxActiveBlocksPerMultiprocessor,
    cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags, cuOccupancyMaxPotentialBlockSize,
    cudaDeviceGetAttribute, cudaDeviceGetByPCIBusId, cudaDeviceGetCacheConfig, cudaDeviceGetLimit,
    cudaDeviceGetPCIBusId, cudaDeviceGetStreamPriorityRange, cudaDeviceSetCacheConfig,
    cudaDeviceSetLimit, cudaFree, cudaFreeAsync, cudaFreeHost, cudaGetDeviceProperties,
    cudaGetErrorName, cudaGraphDestroy, cudaGraphExecDestroy, cudaGraphInstantiateWithFlags,
    cudaGraphLaunch, cudaHostAlloc, cudaHostGetDevicePointer, cudaHostRegister, cudaHostUnregister,
    cudaMalloc, cudaMallocAsync, cudaMallocManaged, cudaMemcpy, cudaMemcpyAsync,
    cudaOccupancyMaxActiveBlocksPerMultiprocessor,
    cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags, cudaPointerGetAttributes,
    cudaSetDevice, cudaSetValidDevices, cudaStreamAttachMemAsync, cudaStreamBeginCapture,
    cudaStreamCreateWithPriority, cudaStreamDestroy, cudaStreamEndCapture, cudaStreamQuery,
    cudaStreamSynchronize, graph_exec_alias_stats, CUcontext, CUdevice, CUdeviceptr, CUdevprop,
    CUfunction, CUgraphExec, CUmodule, CUresult, CUstream, CUuuid, CudaDeviceProp, CudaErrorT,
    CudaFuncCache, CudaGraphExecT, CudaGraphT, CudaLimit, CudaMemcpyKind, CudaMemoryType,
    CudaPointerAttributes, CudaStreamCaptureMode, CudaStreamT,
    CU_DEVICE_ATTRIBUTE_CLOCK_RATE, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS,
    CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, CU_DEVICE_ATTRIBUTE_GLOBAL_L1_CACHE_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_LOCAL_L1_CACHE_SUPPORTED, CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y,
    CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
    CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z,
    CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS,
    CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY,
    CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, CU_DEVICE_ATTRIBUTE_WARP_SIZE,
    CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
};
use core::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::ffi::CString;
use std::sync::Mutex;

static B3_TEST_LOCK: Mutex<()> = Mutex::new(());

const MULTI_STAGE_PTX: &str = concat!(
    ".version 7.8\n",
    ".target sm_80\n",
    ".address_size 64\n",
    ".visible .entry vec_add(\n",
    "    .param .u64 a,\n",
    "    .param .u64 b,\n",
    "    .param .u64 c,\n",
    "    .param .u32 n\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .f32 %f<4>;\n",
    "    .reg .b32 %r<6>;\n",
    "    .reg .b64 %rd<10>;\n",
    "    ld.param.u64 %rd1, [a];\n",
    "    ld.param.u64 %rd2, [b];\n",
    "    ld.param.u64 %rd3, [c];\n",
    "    ld.param.u32 %r1, [n];\n",
    "    mov.u32 %r2, %ctaid.x;\n",
    "    mov.u32 %r3, %ntid.x;\n",
    "    mov.u32 %r4, %tid.x;\n",
    "    mad.lo.s32 %r5, %r2, %r3, %r4;\n",
    "    setp.ge.s32 %p1, %r5, %r1;\n",
    "    @%p1 bra $L_EXIT_ADD;\n",
    "    cvta.to.global.u64 %rd4, %rd1;\n",
    "    cvta.to.global.u64 %rd5, %rd2;\n",
    "    cvta.to.global.u64 %rd6, %rd3;\n",
    "    mul.wide.s32 %rd7, %r5, 4;\n",
    "    add.s64 %rd8, %rd4, %rd7;\n",
    "    add.s64 %rd9, %rd5, %rd7;\n",
    "    ld.global.f32 %f1, [%rd8];\n",
    "    ld.global.f32 %f2, [%rd9];\n",
    "    add.f32 %f3, %f1, %f2;\n",
    "    add.s64 %rd8, %rd6, %rd7;\n",
    "    st.global.f32 [%rd8], %f3;\n",
    "$L_EXIT_ADD:\n",
    "    ret;\n",
    "}\n",
    ".visible .entry relu_scale(\n",
    "    .param .u64 inp,\n",
    "    .param .u64 out,\n",
    "    .param .f32 scale,\n",
    "    .param .u32 n\n",
    ") {\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .f32 %f<5>;\n",
    "    .reg .b32 %r<6>;\n",
    "    .reg .b64 %rd<8>;\n",
    "    ld.param.u64 %rd1, [inp];\n",
    "    ld.param.u64 %rd2, [out];\n",
    "    ld.param.f32 %f1, [scale];\n",
    "    ld.param.u32 %r1, [n];\n",
    "    mov.u32 %r2, %ctaid.x;\n",
    "    mov.u32 %r3, %ntid.x;\n",
    "    mov.u32 %r4, %tid.x;\n",
    "    mad.lo.s32 %r5, %r2, %r3, %r4;\n",
    "    setp.ge.s32 %p1, %r5, %r1;\n",
    "    @%p1 bra $L_EXIT_RELU;\n",
    "    cvta.to.global.u64 %rd3, %rd1;\n",
    "    cvta.to.global.u64 %rd4, %rd2;\n",
    "    mul.wide.s32 %rd5, %r5, 4;\n",
    "    add.s64 %rd6, %rd3, %rd5;\n",
    "    ld.global.f32 %f2, [%rd6];\n",
    "    max.f32 %f3, %f2, 0f00000000;\n",
    "    mul.f32 %f4, %f3, %f1;\n",
    "    add.s64 %rd7, %rd4, %rd5;\n",
    "    st.global.f32 [%rd7], %f4;\n",
    "$L_EXIT_RELU:\n",
    "    ret;\n",
    "}\n\0"
);

extern "C" fn dynamic_smem_per_block_cb(block_size: c_int) -> usize {
    (block_size as usize) * 4
}

#[test]
fn stream_captured_malloc_free_async_packs_transient_activations_and_replays_bit_exact() {
    let _guard = B3_TEST_LOCK.lock().expect("b3 lock");
    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);

    let mut hmod: CUmodule = core::ptr::null_mut();
    assert_eq!(
        cuModuleLoadData(&mut hmod, MULTI_STAGE_PTX.as_ptr() as *const c_void),
        CUresult::CUDA_SUCCESS
    );
    let mut fn_add: CUfunction = core::ptr::null_mut();
    let mut fn_relu: CUfunction = core::ptr::null_mut();
    assert_eq!(
        cuModuleGetFunction(&mut fn_add, hmod, c"vec_add".as_ptr()),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuModuleGetFunction(&mut fn_relu, hmod, c"relu_scale".as_ptr()),
        CUresult::CUDA_SUCCESS
    );

    let mut stream: CudaStreamT = core::ptr::null_mut();
    assert_eq!(
        cudaStreamCreateWithPriority(&mut stream, 0, -1),
        CudaErrorT::CudaSuccess
    );

    let n: u32 = 256;
    let bytes = (n as usize) * 4; // 1024 bytes
    let (mut d_x, mut d_bias1, mut d_bias2, mut d_out) = (
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
    );
    assert_eq!(cudaMalloc(&mut d_x, bytes), CudaErrorT::CudaSuccess);
    assert_eq!(cudaMalloc(&mut d_bias1, bytes), CudaErrorT::CudaSuccess);
    assert_eq!(cudaMalloc(&mut d_bias2, bytes), CudaErrorT::CudaSuccess);
    assert_eq!(cudaMalloc(&mut d_out, bytes), CudaErrorT::CudaSuccess);

    let h_x: Vec<f32> = (0..n).map(|i| (i as f32) - 80.0).collect();
    let h_b1: Vec<f32> = (0..n).map(|i| ((i % 11) as f32) * 3.0).collect();
    let h_b2: Vec<f32> = (0..n).map(|i| ((i % 7) as f32) * -2.0 + 5.0).collect();
    assert_eq!(
        cudaMemcpy(
            d_x,
            h_x.as_ptr() as *const c_void,
            bytes,
            CudaMemcpyKind::HostToDevice
        ),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaMemcpy(
            d_bias1,
            h_b1.as_ptr() as *const c_void,
            bytes,
            CudaMemcpyKind::HostToDevice
        ),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaMemcpy(
            d_bias2,
            h_b2.as_ptr() as *const c_void,
            bytes,
            CudaMemcpyKind::HostToDevice
        ),
        CudaErrorT::CudaSuccess
    );

    // Begin stream capture:
    // - `d_tmp_a`: cudaMallocAsync + cudaFreeAsync inside capture (live in steps 0..=1)
    // - `d_mid_pers`: cudaMallocAsync WITHOUT cudaFreeAsync inside capture (persistent captured buffer!)
    // - `d_tmp_b`: cudaMallocAsync + cudaFreeAsync inside capture (live in steps 2..=3)
    assert_eq!(
        cudaStreamBeginCapture(stream, CudaStreamCaptureMode::cudaStreamCaptureModeGlobal),
        CudaErrorT::CudaSuccess
    );

    let mut d_tmp_a: *mut c_void = core::ptr::null_mut();
    let mut d_mid_pers: *mut c_void = core::ptr::null_mut();
    let mut d_tmp_b: *mut c_void = core::ptr::null_mut();
    assert_eq!(
        cudaMallocAsync(&mut d_tmp_a, bytes, stream),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaMallocAsync(&mut d_mid_pers, bytes, stream),
        CudaErrorT::CudaSuccess
    );

    let mut arg_x = d_x as CUdeviceptr;
    let mut arg_b1 = d_bias1 as CUdeviceptr;
    let mut arg_tmp_a = d_tmp_a as CUdeviceptr;
    let mut arg_mid = d_mid_pers as CUdeviceptr;
    let mut arg_n = n;
    let mut scale0 = 1.5f32;

    // Step 0: d_tmp_a = d_x + d_bias1 (grid 2 x block 128)
    let mut p0: [*mut c_void; 4] = [
        (&mut arg_x as *mut CUdeviceptr) as *mut c_void,
        (&mut arg_b1 as *mut CUdeviceptr) as *mut c_void,
        (&mut arg_tmp_a as *mut CUdeviceptr) as *mut c_void,
        (&mut arg_n as *mut u32) as *mut c_void,
    ];
    assert_eq!(
        cuLaunchKernel(
            fn_add,
            2,
            1,
            1,
            128,
            1,
            1,
            0,
            stream as CUstream,
            p0.as_mut_ptr(),
            core::ptr::null_mut(),
        ),
        CUresult::CUDA_SUCCESS
    );

    // Step 1: d_mid_pers = relu(d_tmp_a) * scale0 (grid 4 x block 64 -> distinct launch geometry)
    let mut p1: [*mut c_void; 4] = [
        (&mut arg_tmp_a as *mut CUdeviceptr) as *mut c_void,
        (&mut arg_mid as *mut CUdeviceptr) as *mut c_void,
        (&mut scale0 as *mut f32) as *mut c_void,
        (&mut arg_n as *mut u32) as *mut c_void,
    ];
    assert_eq!(
        cuLaunchKernel(
            fn_relu,
            4,
            1,
            1,
            64,
            1,
            1,
            0,
            stream as CUstream,
            p1.as_mut_ptr(),
            core::ptr::null_mut(),
        ),
        CUresult::CUDA_SUCCESS
    );
    // Free transient activation `d_tmp_a` inside capture!
    assert_eq!(cudaFreeAsync(d_tmp_a, stream), CudaErrorT::CudaSuccess);

    // Allocate second transient activation `d_tmp_b` inside capture!
    assert_eq!(
        cudaMallocAsync(&mut d_tmp_b, bytes, stream),
        CudaErrorT::CudaSuccess
    );
    assert_ne!(d_tmp_a, d_tmp_b);

    let mut arg_b2 = d_bias2 as CUdeviceptr;
    let mut arg_tmp_b = d_tmp_b as CUdeviceptr;
    let mut arg_out = d_out as CUdeviceptr;
    let mut scale1 = 0.5f32;

    // Step 2: d_tmp_b = d_mid_pers + d_bias2 (grid 2 x block 128)
    let mut p2: [*mut c_void; 4] = [
        (&mut arg_mid as *mut CUdeviceptr) as *mut c_void,
        (&mut arg_b2 as *mut CUdeviceptr) as *mut c_void,
        (&mut arg_tmp_b as *mut CUdeviceptr) as *mut c_void,
        (&mut arg_n as *mut u32) as *mut c_void,
    ];
    assert_eq!(
        cuLaunchKernel(
            fn_add,
            2,
            1,
            1,
            128,
            1,
            1,
            0,
            stream as CUstream,
            p2.as_mut_ptr(),
            core::ptr::null_mut(),
        ),
        CUresult::CUDA_SUCCESS
    );

    // Step 3: d_out = relu(d_tmp_b) * scale1 (grid 4 x block 64)
    let mut p3: [*mut c_void; 4] = [
        (&mut arg_tmp_b as *mut CUdeviceptr) as *mut c_void,
        (&mut arg_out as *mut CUdeviceptr) as *mut c_void,
        (&mut scale1 as *mut f32) as *mut c_void,
        (&mut arg_n as *mut u32) as *mut c_void,
    ];
    assert_eq!(
        cuLaunchKernel(
            fn_relu,
            4,
            1,
            1,
            64,
            1,
            1,
            0,
            stream as CUstream,
            p3.as_mut_ptr(),
            core::ptr::null_mut(),
        ),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(cudaFreeAsync(d_tmp_b, stream), CudaErrorT::CudaSuccess);

    let mut graph: CudaGraphT = core::ptr::null_mut();
    assert_eq!(
        cudaStreamEndCapture(stream, &mut graph),
        CudaErrorT::CudaSuccess
    );
    let mut graph_exec: CudaGraphExecT = core::ptr::null_mut();
    assert_eq!(
        cudaGraphInstantiateWithFlags(&mut graph_exec, graph, 0),
        CudaErrorT::CudaSuccess
    );

    // Verify ExecutableGraph::alias_stats(): 2 transient buffers packed into 1 physical block!
    let stats = graph_exec_alias_stats(graph_exec as CUgraphExec).expect("valid graph_exec");
    assert_eq!(stats.transient_buffers, 2);
    assert_eq!(stats.aliased_buffers, 1);
    assert_eq!(stats.logical_bytes, 2 * bytes);
    assert_eq!(stats.physical_bytes, bytes);
    assert!(stats.saved_bytes >= bytes);

    assert_eq!(cudaGraphLaunch(graph_exec, stream), CudaErrorT::CudaSuccess);
    assert_eq!(cudaStreamSynchronize(stream), CudaErrorT::CudaSuccess);

    let mut h_out = vec![0.0f32; n as usize];
    assert_eq!(
        cudaMemcpy(
            h_out.as_mut_ptr() as *mut c_void,
            d_out,
            bytes,
            CudaMemcpyKind::DeviceToHost
        ),
        CudaErrorT::CudaSuccess
    );
    for i in 0..n as usize {
        let s0_val = h_x[i] + h_b1[i];
        let mid_val = s0_val.max(0.0) * 1.5;
        let s2_val = mid_val + h_b2[i];
        let exp = s2_val.max(0.0) * 0.5;
        assert!(
            (h_out[i] - exp).abs() < 1e-5,
            "idx {i}: got {}, exp {exp}",
            h_out[i]
        );
    }

    // Persistent captured allocation `d_mid_pers` was NOT freed in capture so it remains readable!
    let mut h_mid = vec![0.0f32; n as usize];
    assert_eq!(
        cudaMemcpyAsync(
            h_mid.as_mut_ptr() as *mut c_void,
            d_mid_pers,
            bytes,
            CudaMemcpyKind::DeviceToHost,
            stream
        ),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(cudaStreamSynchronize(stream), CudaErrorT::CudaSuccess);
    for i in 0..n as usize {
        let exp_mid = (h_x[i] + h_b1[i]).max(0.0) * 1.5;
        assert!((h_mid[i] - exp_mid).abs() < 1e-5);
    }

    assert_eq!(cudaGraphExecDestroy(graph_exec), CudaErrorT::CudaSuccess);
    assert_eq!(cudaGraphDestroy(graph), CudaErrorT::CudaSuccess);
    assert_eq!(cudaStreamDestroy(stream), CudaErrorT::CudaSuccess);
    assert_eq!(cudaFree(d_x), CudaErrorT::CudaSuccess);
    assert_eq!(cudaFree(d_bias1), CudaErrorT::CudaSuccess);
    assert_eq!(cudaFree(d_bias2), CudaErrorT::CudaSuccess);
    assert_eq!(cudaFree(d_out), CudaErrorT::CudaSuccess);
    assert_eq!(cuModuleUnload(hmod), CUresult::CUDA_SUCCESS);
}

#[test]
fn ggml_cuda_dropin_abi_occupancy_pointer_host_pci_limits_and_attributes() {
    let _guard = B3_TEST_LOCK.lock().expect("b3 lock");
    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);

    // 1. Occupancy queries (Runtime + Driver + WithFlags + B2D callback)
    let mut hmod: CUmodule = core::ptr::null_mut();
    assert_eq!(
        cuModuleLoadData(&mut hmod, MULTI_STAGE_PTX.as_ptr() as *const c_void),
        CUresult::CUDA_SUCCESS
    );
    let mut fn_add: CUfunction = core::ptr::null_mut();
    assert_eq!(
        cuModuleGetFunction(&mut fn_add, hmod, c"vec_add".as_ptr()),
        CUresult::CUDA_SUCCESS
    );

    let (mut max_thr, mut smem_bytes) = (0, -1);
    assert_eq!(
        cuFuncGetAttribute(&mut max_thr, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn_add),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuFuncGetAttribute(&mut smem_bytes, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn_add),
        CUresult::CUDA_SUCCESS
    );
    assert!(max_thr >= 256);
    assert!(smem_bytes >= 0);
    assert_eq!(
        cuFuncSetAttribute(fn_add, 8, 4096),
        CUresult::CUDA_SUCCESS
    );

    let (mut rt_blocks, mut rt_blocks_flags, mut cu_blocks, mut cu_blocks_flags) = (0, 0, 0, 0);
    assert_eq!(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mut rt_blocks, core::ptr::null(), 256, 0),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
            &mut rt_blocks_flags,
            core::ptr::null(),
            256,
            0,
            1
        ),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cuOccupancyMaxActiveBlocksPerMultiprocessor(&mut cu_blocks, fn_add, 256, 0),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
            &mut cu_blocks_flags,
            fn_add,
            256,
            0,
            1
        ),
        CUresult::CUDA_SUCCESS
    );
    assert!(rt_blocks > 0 && rt_blocks == rt_blocks_flags);
    assert_eq!(cu_blocks, cu_blocks_flags);
    assert!(cu_blocks > 0);

    let (mut min_grid, mut best_block) = (0, 0);
    assert_eq!(
        cuOccupancyMaxPotentialBlockSize(
            &mut min_grid,
            &mut best_block,
            fn_add,
            Some(dynamic_smem_per_block_cb),
            512,
            512
        ),
        CUresult::CUDA_SUCCESS
    );
    assert!(min_grid > 0 && best_block > 0 && best_block <= 512);

    // 2. Host pinning, registration, device pointer mapping, and cudaPointerGetAttributes
    let mut unreg_buf = vec![42u32; 64];
    let mut pa = CudaPointerAttributes::default();
    assert_eq!(
        cudaPointerGetAttributes(&mut pa, unreg_buf.as_ptr() as *const c_void),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(pa.type_, CudaMemoryType::cudaMemoryTypeUnregistered);
    assert!(pa.devicePointer.is_null());
    assert!(pa.hostPointer.is_null());

    assert_eq!(
        cudaHostRegister(unreg_buf.as_mut_ptr() as *mut c_void, 256, 0x02),
        CudaErrorT::CudaSuccess
    );
    let mut mapped_dev_ptr: *mut c_void = core::ptr::null_mut();
    assert_eq!(
        cudaHostGetDevicePointer(
            &mut mapped_dev_ptr,
            unreg_buf.as_mut_ptr() as *mut c_void,
            0
        ),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(mapped_dev_ptr, unreg_buf.as_mut_ptr() as *mut c_void);

    assert_eq!(
        cudaPointerGetAttributes(&mut pa, (unreg_buf.as_ptr() as usize + 16) as *const c_void),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(pa.type_, CudaMemoryType::cudaMemoryTypeHost);
    assert_eq!(
        pa.hostPointer,
        (unreg_buf.as_ptr() as usize + 16) as *mut c_void
    );
    assert_eq!(
        pa.devicePointer,
        (unreg_buf.as_ptr() as usize + 16) as *mut c_void
    );
    assert_eq!(
        cudaHostUnregister(unreg_buf.as_mut_ptr() as *mut c_void),
        CudaErrorT::CudaSuccess
    );

    let mut h_alloc: *mut c_void = core::ptr::null_mut();
    assert_eq!(cudaHostAlloc(&mut h_alloc, 512, 0), CudaErrorT::CudaSuccess);
    assert_eq!(
        cudaPointerGetAttributes(&mut pa, h_alloc as *const c_void),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(pa.type_, CudaMemoryType::cudaMemoryTypeHost);
    assert_eq!(cudaFreeHost(h_alloc), CudaErrorT::CudaSuccess);

    let mut d_dev: *mut c_void = core::ptr::null_mut();
    assert_eq!(cudaMalloc(&mut d_dev, 512), CudaErrorT::CudaSuccess);
    assert_eq!(
        cudaPointerGetAttributes(&mut pa, (d_dev as usize + 32) as *const c_void),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(pa.type_, CudaMemoryType::cudaMemoryTypeDevice);
    assert_eq!(pa.device, 0);
    assert_eq!(pa.devicePointer, (d_dev as usize + 32) as *mut c_void);
    assert!(pa.hostPointer.is_null());
    assert_eq!(cudaFree(d_dev), CudaErrorT::CudaSuccess);

    let mut d_managed: *mut c_void = core::ptr::null_mut();
    assert_eq!(
        cudaMallocManaged(&mut d_managed, 256, 1),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(
        cudaPointerGetAttributes(&mut pa, d_managed as *const c_void),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(pa.type_, CudaMemoryType::cudaMemoryTypeManaged);
    assert_eq!(
        cudaStreamAttachMemAsync(core::ptr::null_mut(), d_managed, 0, 4),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(cudaFree(d_managed), CudaErrorT::CudaSuccess);

    // 3. PCI Bus ID, UUID, Context queries, Stream Priority, Limits, CacheConfig, Error strings
    let mut pci_buf = [0 as c_char; 32];
    assert_eq!(
        cudaDeviceGetPCIBusId(pci_buf.as_mut_ptr(), 32, 0),
        CudaErrorT::CudaSuccess
    );
    let pci_str = unsafe { CStr::from_ptr(pci_buf.as_ptr()) }.to_str().unwrap();
    // KFD reports the physical address, so only the format is portable.
    let fields: Vec<&str> = pci_str.split([':', '.']).collect();
    assert!(
        fields.len() == 4
            && fields.iter().zip([4, 2, 2, 1]).all(|(f, w)| {
                f.len() == w
                    && f.bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            }),
        "malformed PCI bus id {pci_str:?}"
    );

    let mut resolved_rt_dev: c_int = -1;
    assert_eq!(
        cudaDeviceGetByPCIBusId(&mut resolved_rt_dev, pci_buf.as_ptr()),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(resolved_rt_dev, 0);

    let mut cu_pci_buf = [0 as c_char; 32];
    assert_eq!(
        cuDeviceGetPCIBusId(cu_pci_buf.as_mut_ptr(), 32, 0),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        unsafe { CStr::from_ptr(cu_pci_buf.as_ptr()) }.to_str().unwrap(),
        pci_str
    );
    let mut resolved_cu_dev: CUdevice = -1;
    assert_eq!(
        cuDeviceGetByPCIBusId(&mut resolved_cu_dev, cu_pci_buf.as_ptr()),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(resolved_cu_dev, 0);

    let mut uuid1 = CUuuid::default();
    let mut uuid2 = CUuuid::default();
    assert_eq!(cuDeviceGetUuid(&mut uuid1, 0), CUresult::CUDA_SUCCESS);
    assert_eq!(cuDeviceGetUuid_v2(&mut uuid2, 0), CUresult::CUDA_SUCCESS);
    assert_eq!(uuid1, uuid2);

    let mut legacy_prop = CUdevprop::default();
    assert_eq!(
        cuDeviceGetProperties(&mut legacy_prop, 0),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(legacy_prop.maxThreadsPerBlock, 1024);

    let mut ctx_dev: CUdevice = -1;
    let mut api_ver: c_uint = 0;
    assert_eq!(cuCtxGetDevice(&mut ctx_dev), CUresult::CUDA_SUCCESS);
    assert_eq!(ctx_dev, 0);
    assert_eq!(
        cuCtxGetApiVersion(core::ptr::null_mut() as CUcontext, &mut api_ver),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(api_ver, 12000);

    let (mut least_p, mut greatest_p) = (99, 99);
    assert_eq!(
        cudaDeviceGetStreamPriorityRange(&mut least_p, &mut greatest_p),
        CudaErrorT::CudaSuccess
    );
    assert_eq!((least_p, greatest_p), (0, -1));
    let (mut cu_least_p, mut cu_greatest_p) = (99, 99);
    assert_eq!(
        cuCtxGetStreamPriorityRange(&mut cu_least_p, &mut cu_greatest_p),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!((cu_least_p, cu_greatest_p), (0, -1));

    assert_eq!(
        cudaDeviceSetLimit(CudaLimit::cudaLimitStackSize, 4096),
        CudaErrorT::CudaSuccess
    );
    let mut stack_lim: usize = 0;
    assert_eq!(
        cudaDeviceGetLimit(&mut stack_lim, CudaLimit::cudaLimitStackSize),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(stack_lim, 4096);
    assert_eq!(cuCtxSetLimit(0, 8192), CUresult::CUDA_SUCCESS);
    assert_eq!(cuCtxGetLimit(&mut stack_lim, 0), CUresult::CUDA_SUCCESS);
    assert_eq!(stack_lim, 8192);

    assert_eq!(
        cudaDeviceSetCacheConfig(CudaFuncCache::cudaFuncCachePreferL1),
        CudaErrorT::CudaSuccess
    );
    let mut cache_cfg = CudaFuncCache::cudaFuncCachePreferNone;
    assert_eq!(
        cudaDeviceGetCacheConfig(&mut cache_cfg),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(cache_cfg, CudaFuncCache::cudaFuncCachePreferL1);

    let mut valid_devs = [0];
    assert_eq!(
        cudaSetValidDevices(valid_devs.as_mut_ptr(), 1),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(cudaStreamQuery(core::ptr::null_mut()), CudaErrorT::CudaSuccess);

    let rt_err_name = unsafe {
        CStr::from_ptr(cudaGetErrorName(CudaErrorT::CudaSuccess))
            .to_str()
            .unwrap()
    };
    assert_eq!(rt_err_name, "cudaSuccess");
    let mut cu_err_name_ptr: *const c_char = core::ptr::null();
    let mut cu_err_str_ptr: *const c_char = core::ptr::null();
    assert_eq!(
        cuGetErrorName(CUresult::CUDA_SUCCESS, &mut cu_err_name_ptr),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuGetErrorString(CUresult::CUDA_SUCCESS, &mut cu_err_str_ptr),
        CUresult::CUDA_SUCCESS
    );
    assert!(!cu_err_name_ptr.is_null() && !cu_err_str_ptr.is_null());

    // 4. Exhaustive ggml-cuda device attribute consistency check (Runtime + Driver)
    let mut prop = CudaDeviceProp::default();
    assert_eq!(cudaGetDeviceProperties(&mut prop, 0), CudaErrorT::CudaSuccess);

    let expected_attrs: &[(c_int, c_int)] = &[
        (CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, 1024),
        (CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X, 1024),
        (CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y, 1024),
        (CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z, 64),
        (CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, 2_147_483_647),
        (CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y, 65_535),
        (CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z, 65_535),
        (CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, prop.sharedMemPerBlock as c_int),
        (CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY, prop.totalConstMem as c_int),
        (CU_DEVICE_ATTRIBUTE_WARP_SIZE, prop.warpSize),
        (CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK, prop.regsPerBlock),
        (CU_DEVICE_ATTRIBUTE_CLOCK_RATE, prop.clockRate),
        (CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, prop.multiProcessorCount),
        (CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, prop.major),
        (CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, prop.minor),
        (CU_DEVICE_ATTRIBUTE_GLOBAL_L1_CACHE_SUPPORTED, 1),
        (CU_DEVICE_ATTRIBUTE_LOCAL_L1_CACHE_SUPPORTED, 1),
        (
            CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
            prop.sharedMemPerMultiprocessor as c_int,
        ),
        (CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY, 1),
        (CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS, prop.pageableMemoryAccess),
        (CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS, 1),
        (CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, prop.cooperativeLaunch),
        (
            CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
            prop.sharedMemPerBlockOptin as c_int,
        ),
        (CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, 1),
        (CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED, 0),
        (CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED, 1),
    ];

    for &(attr, expected) in expected_attrs {
        let mut rt_val = -999;
        let mut cu_val = -999;
        assert_eq!(
            cudaDeviceGetAttribute(&mut rt_val, attr, 0),
            CudaErrorT::CudaSuccess,
            "cudaDeviceGetAttribute failed for attr={attr}"
        );
        assert_eq!(
            cuDeviceGetAttribute(&mut cu_val, attr, 0),
            CUresult::CUDA_SUCCESS,
            "cuDeviceGetAttribute failed for attr={attr}"
        );
        assert_eq!(rt_val, expected, "attr={attr} runtime mismatch");
        assert_eq!(cu_val, expected, "attr={attr} driver mismatch");
    }

    // 5. Verify cuGetProcAddress_v2 resolves all newly added Driver symbols
    for sym in [
        "cuGetErrorName",
        "cuGetErrorString",
        "cuDeviceGetProperties",
        "cuDeviceGetPCIBusId",
        "cuDeviceGetByPCIBusId",
        "cuDeviceGetUuid",
        "cuDeviceGetUuid_v2",
        "cuCtxGetDevice",
        "cuCtxGetApiVersion",
        "cuCtxGetStreamPriorityRange",
        "cuCtxSetLimit",
        "cuCtxGetLimit",
        "cuCtxSetCacheConfig",
        "cuCtxGetCacheConfig",
        "cuStreamQuery",
        "cuFuncGetAttribute",
        "cuFuncSetAttribute",
        "cuOccupancyMaxActiveBlocksPerMultiprocessor",
        "cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags",
        "cuOccupancyMaxPotentialBlockSize",
        "cuOccupancyMaxPotentialBlockSizeWithFlags",
    ] {
        let c_sym = CString::new(sym).unwrap();
        let mut pfn: *mut c_void = core::ptr::null_mut();
        let mut sym_status: c_int = -1;
        assert_eq!(
            cuGetProcAddress_v2(c_sym.as_ptr(), &mut pfn, 12040, 0, &mut sym_status),
            CUresult::CUDA_SUCCESS,
            "cuGetProcAddress_v2 failed for {sym}"
        );
        assert!(!pfn.is_null(), "null function pointer for {sym}");
        assert_eq!(sym_status, 0);
    }

    assert_eq!(cuModuleUnload(hmod), CUresult::CUDA_SUCCESS);
}
