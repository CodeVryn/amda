//! PTX `bmsk.{clamp,wrap}.b32` (CUB radix sort, in the llama.cpp `sm_75` and `sm_80` PTX),
//! checked against a CPU reference.

use amda_cuda::{
    cuInit, cuLaunchKernel, cuMemAlloc_v2, cuMemFree_v2, cuMemcpyDtoH_v2, cuMemcpyHtoD_v2,
    cuModuleGetFunction, cuModuleLoadData, cuModuleUnload, cuStreamSynchronize, cudaSetDevice,
    CUdeviceptr, CUfunction, CUmodule, CUresult, CudaErrorT,
};
use core::ffi::c_void;
use std::sync::Mutex;

/// The CUDA context is process-wide: the tests of this file run one at a time.
static TEST_LOCK: Mutex<()> = Mutex::new(());

const PTX: &str = r#"
.version 7.8
.target sm_75
.address_size 64

.visible .entry bmsk_clamp(.param .u64 pa, .param .u64 pb, .param .u64 pd)
{
    .reg .b32 %r<5>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [pa];
    ld.param.u64 %rd2, [pb];
    ld.param.u64 %rd3, [pd];
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd4, %r1, 4;
    add.s64 %rd5, %rd1, %rd4;
    add.s64 %rd6, %rd2, %rd4;
    add.s64 %rd7, %rd3, %rd4;
    ld.global.u32 %r2, [%rd5];
    ld.global.u32 %r3, [%rd6];
    bmsk.clamp.b32 %r4, %r2, %r3;
    st.global.u32 [%rd7], %r4;
    ret;
}

.visible .entry bmsk_wrap(.param .u64 pa, .param .u64 pb, .param .u64 pd)
{
    .reg .b32 %r<5>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [pa];
    ld.param.u64 %rd2, [pb];
    ld.param.u64 %rd3, [pd];
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd4, %r1, 4;
    add.s64 %rd5, %rd1, %rd4;
    add.s64 %rd6, %rd2, %rd4;
    add.s64 %rd7, %rd3, %rd4;
    ld.global.u32 %r2, [%rd5];
    ld.global.u32 %r3, [%rd6];
    bmsk.wrap.b32 %r4, %r2, %r3;
    st.global.u32 [%rd7], %r4;
    ret;
}
"#;

fn load_module() -> CUmodule {
    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);
    let ptx = format!("{PTX}\0");
    let mut module: CUmodule = core::ptr::null_mut();
    assert_eq!(
        cuModuleLoadData(&mut module, ptx.as_ptr() as *const c_void),
        CUresult::CUDA_SUCCESS
    );
    module
}

/// Launches `kernel` with `threads` threads, one device buffer per input and one output buffer.
fn run(
    module: CUmodule,
    kernel: &core::ffi::CStr,
    threads: u32,
    inputs: &[&[u32]],
    out_len: usize,
) -> Vec<u32> {
    let mut func: CUfunction = core::ptr::null_mut();
    assert_eq!(
        cuModuleGetFunction(&mut func, module, kernel.as_ptr()),
        CUresult::CUDA_SUCCESS
    );
    let mut bufs: Vec<CUdeviceptr> = Vec::new();
    for input in inputs {
        let mut d: CUdeviceptr = 0;
        let bytes = core::mem::size_of_val(*input);
        assert_eq!(cuMemAlloc_v2(&mut d, bytes), CUresult::CUDA_SUCCESS);
        assert_eq!(
            cuMemcpyHtoD_v2(d, input.as_ptr() as *const c_void, bytes),
            CUresult::CUDA_SUCCESS
        );
        bufs.push(d);
    }
    let mut out = vec![0u32; out_len];
    let out_bytes = core::mem::size_of_val(out.as_slice());
    let mut dd: CUdeviceptr = 0;
    assert_eq!(cuMemAlloc_v2(&mut dd, out_bytes), CUresult::CUDA_SUCCESS);
    bufs.push(dd);
    let mut params: Vec<*mut c_void> = bufs
        .iter_mut()
        .map(|d| (d as *mut CUdeviceptr) as *mut c_void)
        .collect();
    assert_eq!(
        cuLaunchKernel(
            func,
            1,
            1,
            1,
            threads,
            1,
            1,
            0,
            core::ptr::null_mut(),
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        ),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuStreamSynchronize(core::ptr::null_mut()),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuMemcpyDtoH_v2(out.as_mut_ptr() as *mut c_void, dd, out_bytes),
        CUresult::CUDA_SUCCESS
    );
    for d in bufs {
        assert_eq!(cuMemFree_v2(d), CUresult::CUDA_SUCCESS);
    }
    out
}

#[test]
fn ptx_bmsk_makes_mask_of_b_bits_at_bit_a() {
    let _guard = TEST_LOCK.lock().expect("test lock");
    let module = load_module();
    let a = [0u32, 0, 4, 31, 30, 32, 100, 0, 5, 33, 63, 1];
    let b = [0u32, 32, 8, 1, 5, 1, 100, 100, 0, 33, 4, 31];
    let reference = |pos: u32, width: u32| -> u32 { (((1u64 << width) - 1) << pos) as u32 };

    let clamp = run(module, c"bmsk_clamp", a.len() as u32, &[&a, &b], a.len());
    for i in 0..a.len() {
        let expected = reference(a[i].min(32), b[i].min(32));
        assert_eq!(clamp[i], expected, "clamp a={} b={}", a[i], b[i]);
    }

    let wrap = run(module, c"bmsk_wrap", a.len() as u32, &[&a, &b], a.len());
    for i in 0..a.len() {
        let expected = reference(a[i] & 31, b[i] & 31);
        assert_eq!(wrap[i], expected, "wrap a={} b={}", a[i], b[i]);
    }

    assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
}
